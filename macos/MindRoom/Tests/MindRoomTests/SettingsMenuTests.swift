import AppKit
import Combine
import XCTest
@testable import MindRoom

@MainActor
final class SettingsMenuTests: XCTestCase {
    func testDashboardMenuRequiresRunningService() async throws {
        for (output, enabled) in [("Service: running", true), ("Service installed but not running", false)] {
            let runner = MindRoomCommandRunner(processRunner: { _, _ in CommandResult(exitCode: 0, output: output) })
            let refreshed = expectation(description: "Status refreshed")
            let subscription = runner.$serviceStatus.dropFirst().prefix(1).sink { _ in refreshed.fulfill() }
            runner.refreshStatus()
            await fulfillment(of: [refreshed], timeout: 3)
            let menu = NSMenu()
            StatusMenuController(runner: runner).menuNeedsUpdate(menu)
            XCTAssertEqual(menu.items.first { $0.title == "Open Dashboard" }?.isEnabled, enabled)
            withExtendedLifetime(subscription) {}
        }
    }
    func testServiceControlsRequireCompletedSetup() async {
        let toggle = NSSelectorFromString("toggleLocalAgents")
        for (output, hasToggle) in [
            ("No such file", false), ("Service is not installed", false),
            ("Service: running", true), ("Service installed but not running", true),
        ] {
            let runner = MindRoomCommandRunner(processRunner: { _, _ in CommandResult(exitCode: 0, output: output) })
            let refreshed = expectation(description: "Service status refreshed")
            let subscription = runner.$serviceStatus.dropFirst().prefix(1).sink { _ in refreshed.fulfill() }
            runner.refreshStatus()
            await fulfillment(of: [refreshed], timeout: 3)
            let controller = StatusMenuController(runner: runner)
            let menu = NSMenu()
            controller.menuNeedsUpdate(menu)

            XCTAssertEqual(menu.items.contains { $0.action == toggle }, hasToggle, output)
            XCTAssertEqual(menu.items.filter { $0.action == NSSelectorFromString("openLocalAgents") }.count, 1)
            withExtendedLifetime(subscription) {}
        }
    }

    func testLocalAgentsStatusAndComputerAccessHandoffOpenTheirOwnSections() throws {
        let controller = StatusMenuController(runner: MindRoomCommandRunner())
        let menu = NSMenu()
        controller.menuNeedsUpdate(menu)

        for (prefix, expected) in [("Local agents:", AppSection.localAgents), ("Computer Access…", .computerAccess)] {
            let item = try XCTUnwrap(menu.items.first { $0.title.hasPrefix(prefix) })
            XCTAssertTrue(item.isEnabled, "Section shortcuts must remain actionable")
            var selected: AppSection?
            controller.showWindow = { selected = $0 }
            XCTAssertTrue(NSApplication.shared.sendAction(try XCTUnwrap(item.action), to: item.target, from: item))
            XCTAssertEqual(selected, expected)
        }
    }

    func testSettingsMenuRoutesToAppSettings() {
        let controller = StatusMenuController.shared
        let originalShowWindow = controller.showWindow
        defer { controller.showWindow = originalShowWindow }
        var selected: AppSection?
        controller.showWindow = { selected = $0 }

        XCTAssertTrue(NSApplication.shared.sendAction(
            NSSelectorFromString("openSettings"), to: controller, from: nil
        ))
        XCTAssertEqual(selected, .settings)
    }
}
