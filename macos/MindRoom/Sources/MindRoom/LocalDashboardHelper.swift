import CoreFoundation
import Darwin
import Foundation

/// Fetches the dashboard URL and key over the packaged helper's private pipe, without starting a bridge.
final class LocalDashboardHelper: @unchecked Sendable {
    static let shared = LocalDashboardHelper()
    private static let protocolVersion = 1
    private static let maximumLineBytes = 262_144

    // The same lock fences process launch against both task cancellation and app termination.
    private let lock = NSLock()
    private var children: Set<Process> = []
    private var shuttingDown = false

    func configuration() async throws -> LocalDashboardConfiguration {
        try await configuration(invocation: MindRoomRuntime().dashboardHelperInvocation())
    }

    func shutdown() {
        lock.withLock {
            shuttingDown = true
            children.forEach(Self.terminate)
            children.removeAll()
        }
    }

    func configuration(
        invocation: MindRoomCommandInvocation, timeoutMilliseconds: Int = 35_000
    ) async throws -> LocalDashboardConfiguration {
        let id = UUID().uuidString.lowercased()
        let record = #"{"v":\#(Self.protocolVersion),"request_id":"\#(id)","action":"dashboard_configuration","parameters":{}}"#
        let input = Pipe()
        let output = Pipe()
        let child = Process()
        let exited = DispatchSemaphore(value: 0)
        child.executableURL = invocation.executableURL
        child.arguments = invocation.arguments
        child.environment = invocation.environment
        child.standardInput = input.fileHandleForReading
        child.standardOutput = output
        child.standardError = FileHandle.nullDevice
        child.terminationHandler = { _ in exited.signal() }
        try lock.withLock {
            guard !shuttingDown else { throw CancellationError() }
            _ = children.insert(child)
        }

        let result: Result<LocalDashboardConfiguration, Error> = await withTaskCancellationHandler {
            // Pipe I/O is blocking but must neither block the main actor nor outlive the request deadline.
            await withCheckedContinuation { continuation in
                DispatchQueue.global(qos: .userInitiated).async {
                    let result = Result {
                        defer { self.stop(child) }
                        // The single request fits before launch. EOF tells the helper to exit after answering it.
                        try input.fileHandleForWriting.write(contentsOf: Data((record + "\n").utf8))
                        try input.fileHandleForWriting.close()
                        try self.lock.withLock {
                            guard self.children.contains(child) else { throw CancellationError() }
                            try child.run()
                        }
                        let deadline = DispatchTime.now() + .milliseconds(timeoutMilliseconds)
                        return try Self.readConfiguration(output.fileHandleForReading, id: id, exited: exited, deadline: deadline)
                    }
                    continuation.resume(returning: result)
                }
            }
        } onCancel: {
            self.stop(child)
        }
        try Task.checkCancellation()
        guard lock.withLock({ !shuttingDown }) else { throw CancellationError() }
        do {
            return try result.get()
        } catch {
            // Never surface subprocess diagnostics or JSON containing dashboard credentials.
            throw (error as? LocalDashboardError) ?? LocalDashboardError.connectionFailed
        }
    }

    private func stop(_ child: Process) {
        lock.withLock {
            if children.remove(child) != nil { Self.terminate(child) }
        }
    }

    private static func terminate(_ child: Process) {
        guard child.isRunning else { return }
        let pid = child.processIdentifier
        // Foundation starts the helper in its own process group. Include any stalled launchctl/lsof.
        kill(getpgid(pid) == pid ? -pid : pid, SIGKILL)
    }

    private static func readConfiguration(
        _ pipe: FileHandle, id: String, exited: DispatchSemaphore, deadline: DispatchTime
    ) throws -> LocalDashboardConfiguration {
        let response = try readResponse(from: pipe, id: id, deadline: deadline)
        guard exited.wait(timeout: deadline) == .success else { throw LocalDashboardError.connectionFailed }
        if response["ok"] as? Bool == false,
           (response["error"] as? [String: Any])?["code"] as? String == "dashboard_configuration_invalid" {
            throw LocalDashboardError.invalidConfiguration
        }
        guard response["ok"] as? Bool == true, let result = response["result"] as? [String: Any] else {
            throw LocalDashboardError.connectionFailed
        }
        guard let url = result["url"] as? String,
              result["api_key"] == nil || result["api_key"] is NSNull || result["api_key"] is String else {
            throw LocalDashboardError.invalidConfiguration
        }
        return try LocalDashboardConfiguration(url: url, apiKey: result["api_key"] as? String)
    }

    private static func readResponse(
        from pipe: FileHandle, id: String, deadline: DispatchTime
    ) throws -> [String: Any] {
        var descriptor = pollfd(fd: pipe.fileDescriptor, events: Int16(POLLIN), revents: 0)
        var chunk = [UInt8](repeating: 0, count: 8192)
        var buffer = Data()
        var response: [String: Any]?
        while true {
            let now = DispatchTime.now()
            guard now < deadline else { break }
            let remaining = deadline.uptimeNanoseconds - now.uptimeNanoseconds
            let ready = poll(&descriptor, 1, Int32(remaining / 1_000_000))
            if ready == -1 && errno == EINTR { continue }
            guard ready > 0 else { break }
            let count = chunk.withUnsafeMutableBytes { Darwin.read(descriptor.fd, $0.baseAddress, $0.count) }
            if count == -1 && errno == EINTR { continue }
            if count == 0, let response { return response }
            guard count > 0 else { break }
            buffer.append(contentsOf: chunk.prefix(count))
            while let newline = buffer.firstIndex(of: 0x0A) {
                let line = buffer[..<newline]
                guard line.count <= maximumLineBytes else { throw LocalDashboardError.connectionFailed }
                if response == nil { response = try matchingResponse(line, id: id) }
                buffer.removeSubrange(...newline)
            }
            guard buffer.count <= maximumLineBytes else { break }
        }
        throw LocalDashboardError.connectionFailed
    }

    private static func matchingResponse(_ line: Data, id: String) throws -> [String: Any]? {
        guard let message = try JSONSerialization.jsonObject(with: line) as? [String: Any],
              let version = message["v"] as? NSNumber, CFGetTypeID(version) != CFBooleanGetTypeID(),
              !["f", "d", "D"].contains(String(cString: version.objCType)),
              let type = message["type"] as? String else { throw LocalDashboardError.connectionFailed }
        // Startup frames advertise the helper's version, while replies echo the request's version.
        if type == "hello" || type == "status" {
            guard version.intValue == 1 || version.intValue == 2 else { throw LocalDashboardError.connectionFailed }
            return nil
        }
        guard type == "response", version.intValue == protocolVersion, let replyID = message["request_id"] as? String else {
            throw LocalDashboardError.connectionFailed
        }
        return replyID == id ? message : nil
    }
}
