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

    private func request(_ script: String, timeoutMilliseconds: Int = 5_000) async throws -> LocalDashboardConfiguration {
        let readRequest = #"""
            IFS= read -r request || exit 1
            IFS= read -r extra && exit 2
            id=${request#*'"request_id":"'}
            id=${id%%\"*}
            [ "$request" = "{\"v\":1,\"request_id\":\"$id\",\"action\":\"dashboard_configuration\",\"parameters\":{}}" ] || exit 3
            """#
        let invocation = MindRoomCommandInvocation(executableURL: URL(fileURLWithPath: "/bin/sh"),
                                                    arguments: ["-c", readRequest + "\n" + script], environment: [:])
        return try await LocalDashboardHelper.configuration(invocation: invocation, timeoutMilliseconds: timeoutMilliseconds)
    }
}
