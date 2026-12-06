import CoreFoundation
import Darwin
import Foundation

/// Fetches the dashboard URL and key over the packaged helper's private pipe, without starting a bridge.
struct LocalDashboardHelper {
    private static let protocolVersion = 1
    private static let maximumLineBytes = 262_144

    static func configuration() async throws -> LocalDashboardConfiguration {
        try await configuration(invocation: MindRoomRuntime().dashboardHelperInvocation())
    }

    static func configuration(
        invocation: MindRoomCommandInvocation, timeoutMilliseconds: Int = 35_000
    ) async throws -> LocalDashboardConfiguration {
        // Pipe I/O is blocking but must neither block the main actor nor outlive the request deadline.
        try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                do {
                    let config = try requestConfiguration(invocation, timeoutMilliseconds: timeoutMilliseconds)
                    continuation.resume(returning: config)
                } catch {
                    // Never surface subprocess diagnostics or JSON containing dashboard credentials.
                    continuation.resume(throwing: (error as? LocalDashboardError) ?? .connectionFailed)
                }
            }
        }
    }

    private static func requestConfiguration(
        _ invocation: MindRoomCommandInvocation, timeoutMilliseconds: Int
    ) throws -> LocalDashboardConfiguration {
        let id = UUID().uuidString.lowercased()
        let record = #"{"v":\#(protocolVersion),"request_id":"\#(id)","action":"dashboard_configuration","parameters":{}}"#
        let input = Pipe()
        // The single small request fits in the pipe before launch. EOF tells the helper to exit after answering it.
        try input.fileHandleForWriting.write(contentsOf: Data((record + "\n").utf8))
        try input.fileHandleForWriting.close()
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
        try child.run()
        defer { if child.isRunning { kill(child.processIdentifier, SIGKILL) } }

        let deadline = DispatchTime.now() + .milliseconds(timeoutMilliseconds)
        let response = try readResponse(from: output.fileHandleForReading, id: id, deadline: deadline)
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
              version.intValue == protocolVersion, !["f", "d", "D"].contains(String(cString: version.objCType)),
              let type = message["type"] as? String else { throw LocalDashboardError.connectionFailed }
        // Neither the hello capabilities nor account/permission status are part of the dashboard contract.
        if type == "hello" || type == "status" { return nil }
        guard type == "response", let replyID = message["request_id"] as? String else {
            throw LocalDashboardError.connectionFailed
        }
        return replyID == id ? message : nil
    }
}
