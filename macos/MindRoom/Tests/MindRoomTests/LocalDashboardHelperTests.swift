import Darwin
import Foundation
import XCTest
@testable import MindRoom

final class LocalDashboardHelperTests: XCTestCase {
    func testReadsOnlyCorrelatedDashboardReplyAfterMultiAccountStatus() async throws {
        for key in [#""fixture-key""#, "null"] {
            let reply = #"{"v":1,"type":"response","request_id":"%s","ok":true,"result":{"url":"http://localhost:8877","api_key":\#(key)}}"#
            let configuration = try await request("""
                printf '%s\\n' '{"v":1,"type":"hello","capabilities":["multi_account"]}'
                printf '%s\\n' '{"v":1,"type":"status","status":{"device":{},"accounts":{"account":{}}}}'
                printf '%s\\n' '{"v":1,"type":"response","request_id":"other","ok":true,"result":{}}'
                printf '\(reply)\\n' "$id"
                """)
            XCTAssertEqual(configuration.url.absoluteString, "http://127.0.0.1:8877")
            XCTAssertEqual(configuration.apiKey, key == "null" ? nil : "fixture-key")
        }
    }

    func testReadsVersionOneDashboardReplyAfterVersionTwoStartupFrames() async throws {
        let configuration = try await request(#"""
            printf '%s\n' '{"v":2,"type":"hello","protocol_version":2,"capabilities":["multi_account"]}'
            printf '%s\n' '{"v":2,"type":"status","sequence":1,"status":{"device":{},"accounts":{}}}'
            printf '{"v":1,"type":"response","request_id":"%s","ok":true,"result":{"url":"http://localhost:8877","api_key":"fixture-key"}}\n' "$id"
            """#)
        XCTAssertEqual(configuration.url.absoluteString, "http://127.0.0.1:8877")
        XCTAssertEqual(configuration.apiKey, "fixture-key")
    }

    func testRejectsInvalidStartupVersionsAndVersionTwoDashboardReplies() async {
        let validReply = #"""
            printf '{"v":1,"type":"response","request_id":"%s","ok":true,"result":{"url":"http://localhost:8877"}}\n' "$id"
            """#
        let invalidFrames = [
            #"printf '%s\n' '{"v":3,"type":"hello"}'"#,
            #"printf '%s\n' '{"v":true,"type":"status"}'"#,
            #"printf '%s\n' '{"v":2.0,"type":"status"}'"#,
            validReply.replacingOccurrences(of: #""v":1"#, with: #""v":2"#),
        ]
        for frame in invalidFrames {
            do {
                _ = try await request(frame + "\n" + validReply)
                XCTFail("An invalid protocol version must fail: \(frame)")
            } catch {
                XCTAssertEqual(error.localizedDescription, LocalDashboardError.connectionFailed.localizedDescription)
            }
        }
    }

    func testMapsKnownHelperErrorWithoutExposingItsText() async {
        do {
            _ = try await request(#"""
                printf 'private stderr\n' >&2
                printf '{"v":1,"type":"response","request_id":"%s","ok":false,"error":{"code":"dashboard_configuration_invalid","message":"private helper error"}}\n' "$id"
                """#)
            XCTFail("Invalid configuration must fail")
        } catch {
            XCTAssertEqual(error.localizedDescription, LocalDashboardError.invalidConfiguration.localizedDescription)
        }
    }

    func testOversizedOutputAndMissingResponseFailClosed() async {
        for script in ["/usr/bin/head -c 262145 /dev/zero", "exit 0"] {
            do {
                _ = try await request(script)
                XCTFail("A valid dashboard reply is required")
            } catch {
                XCTAssertEqual(error.localizedDescription, LocalDashboardError.connectionFailed.localizedDescription)
            }
        }
    }

    func testHelperThatNeverRepliesTimesOut() async {
        let start = ContinuousClock.now
        do {
            _ = try await request("exec /bin/sleep 15", timeoutMilliseconds: 250)
            XCTFail("An unresponsive helper must fail")
        } catch {
            XCTAssertEqual(error.localizedDescription, LocalDashboardError.connectionFailed.localizedDescription)
            XCTAssertLessThan(start.duration(to: .now), .seconds(5))
        }
    }

    func testCancellingLookupKillsHelperAndItsSubprocess() async throws {
        try await assertLookupStops { _, task in task.cancel() }
    }

    func testShutdownKillsHelperAndItsSubprocessAndPreventsAnotherLaunch() async throws {
        try await assertLookupStops { helper, _ in helper.shutdown() }
        let helper = LocalDashboardHelper()
        helper.shutdown()
        do {
            _ = try await helper.configuration(invocation: invocation("exit 0"))
            XCTFail("A shut down helper must not start another lookup")
        } catch is CancellationError {
            // Shutdown fences new lookups before launch.
        }
    }

    private func assertLookupStops(
        _ stop: (LocalDashboardHelper, Task<LocalDashboardConfiguration, Error>) -> Void
    ) async throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let marker = folder.appendingPathComponent("pids")
        let helper = LocalDashboardHelper()
        defer { helper.shutdown() }
        let request = invocation(#"""
            /bin/sleep 30 &
            printf '%s %s\n' "$$" "$!" > "$1"
            wait
            """#, arguments: [marker.path])
        let task = Task { try await helper.configuration(invocation: request, timeoutMilliseconds: 30_000) }
        defer { task.cancel() }
        var pids: [Int32] = []
        try await waitUntil {
            if let line = try? String(contentsOf: marker), line.hasSuffix("\n") {
                pids = line.split(whereSeparator: \.isWhitespace).compactMap { Int32($0) }
            }
            return pids.count == 2
        }
        XCTAssertTrue(pids.allSatisfy { kill($0, 0) == 0 }, "Both processes must be running before cancellation")

        stop(helper, task)

        try await waitUntil { pids.allSatisfy { kill($0, 0) == -1 && errno == ESRCH } }
        do {
            _ = try await task.value
            XCTFail("A stopped lookup must not return a dashboard configuration")
        } catch is CancellationError {
            // The request unwinds without waiting for its normal deadline.
        }
    }

    private func waitUntil(_ condition: () -> Bool) async throws {
        let deadline = ContinuousClock.now + .seconds(5)
        while !condition() {
            guard ContinuousClock.now < deadline else {
                throw FixtureError.timeoutWaitingForHelper
            }
            try await Task.sleep(for: .milliseconds(10))
        }
    }

    private enum FixtureError: Error { case timeoutWaitingForHelper }

    private func request(_ script: String, timeoutMilliseconds: Int = 5_000) async throws -> LocalDashboardConfiguration {
        try await LocalDashboardHelper().configuration(invocation: invocation(script), timeoutMilliseconds: timeoutMilliseconds)
    }

    private func invocation(_ script: String, arguments: [String] = []) -> MindRoomCommandInvocation {
        let readRequest = #"""
            IFS= read -r request || exit 1
            IFS= read -r extra && exit 2
            id=${request#*'"request_id":"'}
            id=${id%%\"*}
            [ "$request" = "{\"v\":1,\"request_id\":\"$id\",\"action\":\"dashboard_configuration\",\"parameters\":{}}" ] || exit 3
            """#
        return MindRoomCommandInvocation(executableURL: URL(fileURLWithPath: "/bin/sh"),
                                         arguments: ["-c", readRequest + "\n" + script, "fixture"] + arguments, environment: [:])
    }
}
