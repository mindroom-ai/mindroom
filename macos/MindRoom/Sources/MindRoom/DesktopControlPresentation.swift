import Foundation

enum DesktopControlSection: Int, CaseIterable, Hashable {
    case setup, access, permissions, session

    var title: String {
        switch self {
        case .setup: "Connect"
        case .access: "Access"
        case .permissions: "Permissions"
        case .session: "Start"
        }
    }
}

enum DesktopAccessCapability: CaseIterable, Hashable {
    case applications, folders, shell

    var title: String {
        switch self {
        case .applications: "Applications"
        case .folders: "Read-only folders"
        case .shell: "Shell commands"
        }
    }

    var symbol: String {
        switch self {
        case .applications: "app.badge.checkmark"
        case .folders: "folder"
        case .shell: "terminal"
        }
    }
}

enum DesktopStartBlocker {
    case starting, running, faulted, busy, setup, unsavedAccess, noAccess, permissions

    var message: String {
        switch self {
        case .starting: "Computer access is starting. You can select Stop to cancel."
        case .running: "Computer access is already running. Select Stop to end this session."
        case .faulted: "The previous session needs attention. Select Stop before starting again."
        case .busy: "Another action is in progress. Wait for it to finish before starting."
        case .setup: "Connect your agent and sign in before starting computer access."
        case .unsavedAccess: "Save or discard your access changes before starting."
        case .noAccess: "Choose at least one app, read-only folder, or shell access and save it before starting."
        case .permissions: "Selected apps need Accessibility and Screen Recording for this copy of MindRoom before starting."
        }
    }

    var destination: DesktopControlSection? {
        switch self {
        case .setup: .setup
        case .unsavedAccess, .noAccess: .access
        case .permissions: .permissions
        default: nil
        }
    }
}

enum DesktopAccessSaveAction {
    case setup, save, stopAndSave

    func title(saving: String) -> String {
        switch self {
        case .setup: "Continue Setup"
        case .save: saving
        case .stopAndSave: "Stop and Save…"
        }
    }
}

enum DesktopShellApprovalState: Equatable {
    case off, askEachTime, pending(DesktopShellRequest), autoApprove(seconds: Int), untilRevoked

    var isPending: Bool {
        if case .pending = self { true } else { false }
    }

    var label: String? {
        switch self {
        case .off: nil
        case .askEachTime: "Shell asks for each command"
        case .pending: "Shell command waiting for approval"
        case let .autoApprove(seconds): "Shell auto-approval · \(desktopDurationLabel(seconds)) left"
        case .untilRevoked: "Shell auto-approval until you stop it"
        }
    }
}

extension DesktopShellAutoApproval {
    var title: String {
        switch self {
        case let .minutes(minutes): "\(minutes) Minutes"
        case .untilStopped: "Until I Stop"
        }
    }
}

extension DesktopShellStatus {
    /// Revoking would end auto-approval or stop a command that was already approved.
    var hasRevocableWork: Bool {
        autoApproveUntilRevoked || autoApproveRemainingSeconds > 0 || activeRequestID != nil
            || handles.contains { $0.state == "running" }
    }
}

extension DesktopShellHandle {
    /// A handle stopped by `kill_shell` or the local Kill button reports `killed`; any other finish is `completed`.
    var stateLabel: String {
        switch state {
        case "running": "Running"
        case "killed": "Killed"
        default: "Finished"
        }
    }
}

extension DesktopShellRequest {
    var displayCommand: String { desktopSafePreview(command) }
    var displayCwd: String { desktopSafePreview(cwd) }
    var displayRequesterID: String { desktopSafePreview(requesterID) }
    var displayAgentName: String { desktopSafePreview(agentName) }
    var hasEscapedCharacters: Bool {
        [command, cwd, requesterID, agentName].contains(where: desktopPreviewEscapes)
    }
    /// Look-alike letters and punctuation, such as Cyrillic U+0430 or U+2024, read as an ASCII host or path.
    var hasNonASCIICharacters: Bool { !asciiEscapedFields.isEmpty }
    /// One labeled line per field that contains non-ASCII characters, with every one of them escaped.
    var asciiEscapedFields: String {
        [("Command", command), ("Working folder", cwd), ("Agent", agentName), ("Requester", requesterID)]
            .filter { !$0.1.unicodeScalars.allSatisfy(\.isASCII) }
            .map { "\($0.0): \(desktopSafePreview($0.1, escapingNonASCII: true))" }
            .joined(separator: "\n")
    }
    var escapeWarning: String? {
        let clauses = [
            hasEscapedCharacters ? "control, text-direction, invisible, or non-ASCII space characters, shown as \\u{…}" : nil,
            hasNonASCIICharacters ? "non-ASCII characters that can look like ASCII; the fields with them escaped follow" : nil,
        ].compactMap { $0 }
        return clauses.isEmpty ? nil : "This request contains \(clauses.joined(separator: ", and "))."
    }

    /// Counted like the helper and the terminal prompt: Unicode scalars, and lines split at newlines.
    var commandSizeLabel: String {
        let characters = command.unicodeScalars.count
        let lines = command.unicodeScalars.filter { $0 == "\n" }.count + 1
        return "\(characters) \(characters == 1 ? "character" : "characters") on \(lines) \(lines == 1 ? "line" : "lines")"
    }
}

/// Escapes control, format, text-direction, invisible, and non-ASCII space characters so remote text cannot hide what runs.
/// Ordinary newlines and ASCII spaces stay readable; everything escaped appears as `\u{…}`.
func desktopSafePreview(_ text: String, escapingNonASCII: Bool = false) -> String {
    var preview = ""
    for scalar in text.unicodeScalars {
        if isHiddenPreviewScalar(scalar) || (escapingNonASCII && !scalar.isASCII) {
            preview += "\\u{\(String(scalar.value, radix: 16, uppercase: true))}"
        } else {
            preview.unicodeScalars.append(scalar)
        }
    }
    return preview
}

func desktopPreviewEscapes(_ text: String) -> Bool {
    text.unicodeScalars.contains(where: isHiddenPreviewScalar)
}

/// Symbols that render as empty space without being default-ignorable; the helper refuses long runs of them too.
private let desktopBlankSymbols: Set<Unicode.Scalar> = ["\u{2800}", "\u{1D159}"]

private func isHiddenPreviewScalar(_ scalar: Unicode.Scalar) -> Bool {
    // Default-ignorable letters and marks, such as Hangul fillers and variation selectors, render as nothing.
    if scalar.properties.isDefaultIgnorableCodePoint || desktopBlankSymbols.contains(scalar) { return true }
    switch scalar.properties.generalCategory {
    case .control: return scalar != "\n"
    // Look-alike and wide spaces could disguise a command or pad it out of view.
    case .spaceSeparator: return scalar != " "
    case .format, .lineSeparator, .paragraphSeparator, .privateUse, .surrogate, .unassigned: return true
    default: return false
    }
}

func desktopDurationLabel(_ seconds: Int) -> String {
    "\(seconds / 60)m \(seconds % 60)s"
}

private struct DesktopPairingIdentity: Encodable {
    struct Session: Encodable {
        let homeserver: String
        let userID: String
        let deviceID: String
    }

    struct Controller: Encodable {
        let userID: String
        let deviceID: String
        let ed25519: String
        let allowedRequesterIDs: [String]
        let allowedAgentNames: [String]

        init(_ status: DesktopControllerConfigStatus) {
            userID = status.userID
            deviceID = status.deviceID
            ed25519 = status.ed25519
            allowedRequesterIDs = Self.sortedUnique(status.allowedRequesterIDs)
            allowedAgentNames = Self.sortedUnique(status.allowedAgentNames)
        }

        // The helper compares exact strings, whereas Swift String equality folds canonically equivalent Unicode.
        private static func sortedUnique(_ values: [String]) -> [String] {
            Set(values.map { Array($0.utf8) }).sorted { $0.lexicographicallyPrecedes($1) }
                .map { String(decoding: $0, as: UTF8.self) }
        }

        private var sortFields: [[String]] { [[userID, deviceID, ed25519], allowedRequesterIDs, allowedAgentNames] }

        static func < (lhs: Self, rhs: Self) -> Bool {
            func precedes(_ left: String, _ right: String) -> Bool { left.utf8.lexicographicallyPrecedes(right.utf8) }
            for (left, right) in zip(lhs.sortFields, rhs.sortFields) {
                if left.lexicographicallyPrecedes(right, by: precedes) { return true }
                if right.lexicographicallyPrecedes(left, by: precedes) { return false }
            }
            return false
        }
    }

    let version = 1
    let session: Session
    let controllers: [Controller]
}

extension DesktopStatus {
    var hasSavedConnection: Bool {
        config.state == "ready" && config.enabled && pairing.sessionState == .ready
    }

    var hasRequiredPermissions: Bool {
        permissions.accessibility.state == "granted" && permissions.screenRecording.state == "granted"
    }

    var isBridgeOnline: Bool {
        bridge.state == "observe_only" || bridge.state == "control"
    }

    var savedAppIDs: [String] { config.allowedAppIDs ?? [] }

    var effectiveControllers: [DesktopControllerConfigStatus]? {
        if let controllers = config.controllers {
            guard !controllers.isEmpty, controllers.allSatisfy({
                !$0.userID.isEmpty && !$0.deviceID.isEmpty && !$0.ed25519.isEmpty
            }) else { return nil }
            return controllers
        }
        // Older helpers describe just one controller in the top-level status fields.
        guard let userID = config.controllerUserID, !userID.isEmpty,
              let deviceID = config.controllerDeviceID, !deviceID.isEmpty,
              let ed25519 = pairing.controllerFingerprint, !ed25519.isEmpty else { return nil }
        return [DesktopControllerConfigStatus(
            controllerKey: nil, userID: userID, deviceID: deviceID, ed25519: ed25519,
            allowedRequesterIDs: config.allowedRequesterIDs ?? [], allowedAgentNames: config.allowedAgentNames ?? []
        )]
    }

    /// Names who holds this Mac's connection; the app remembers full control for exactly this pairing.
    var pairingIdentity: String? {
        guard hasSavedConnection, let controllers = effectiveControllers,
              let homeserver = pairing.homeserver, !homeserver.isEmpty,
              let userID = pairing.userID, !userID.isEmpty,
              let deviceID = pairing.deviceID, !deviceID.isEmpty else { return nil }
        let sorted = controllers.map(DesktopPairingIdentity.Controller.init).sorted(by: <)
        let payload = DesktopPairingIdentity(
            session: .init(homeserver: homeserver, userID: userID, deviceID: deviceID),
            controllers: sorted.enumerated().compactMap { index, controller in
                index == 0 || sorted[index - 1] < controller ? controller : nil
            }
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        return (try? encoder.encode(payload)).map { String(decoding: $0, as: UTF8.self) }
    }

    func matchesPairingIdentity(_ identity: String) -> Bool {
        pairingIdentity?.utf8.elementsEqual(identity.utf8) == true
    }

    /// Screen and input permissions matter only for saved apps; folders and shell never need them.
    var needsGUIPermissions: Bool { !savedAppIDs.isEmpty }

    var hasSavedLocalAccess: Bool { !config.fileRoots.isEmpty || config.shellEnabled }

    /// A browser alone is not enough: browser control needs the GUI provider that saved apps start.
    var hasSavedAccess: Bool { needsGUIPermissions || hasSavedLocalAccess }

    var startActionTitle: String { hasSavedLocalAccess ? "Start Access" : "Start Observe Only" }

    var savedAccessSummary: String? {
        var parts: [String] = []
        if let apps = savedAppsLabel { parts.append(apps) }
        if let folders = savedFoldersLabel { parts.append(folders) }
        if config.shellEnabled { parts.append("Shell") }
        return parts.isEmpty ? nil : parts.joined(separator: " · ")
    }

    private var savedAppsLabel: String? {
        guard !savedAppIDs.isEmpty else { return nil }
        let count = savedAppIDs.filter { $0 != "primary-screen" }.count
        let appLabel = count == 1 ? "1 app" : "\(count) apps"
        guard savedAppIDs.contains("primary-screen") else { return appLabel }
        return count == 0 ? "Screen" : "\(appLabel) + screen"
    }

    private var savedFoldersLabel: String? {
        switch config.fileRoots.count {
        case 0: nil
        case 1: "1 folder"
        case let count: "\(count) folders"
        }
    }

    var shellApprovalState: DesktopShellApprovalState {
        guard isBridgeOnline, shell.enabled else { return .off }
        if let pending = shell.pending { return .pending(pending) }
        if shell.autoApproveUntilRevoked { return .untilRevoked }
        let remaining = shell.autoApproveRemainingSeconds
        return remaining > 0 ? .autoApprove(seconds: remaining) : .askEachTime
    }

    /// Shell commands can change anything the account can, so GUI modes are named only for apps.
    func accessModeLabel(controlRemainingSeconds: Int) -> String {
        switch bridge.state {
        case "observe_only", "control":
            if bridge.state == "control", authority.controlScope == "computer" { return "Full control" }
            let appMode = bridge.state == "control"
                ? "Control · \(desktopDurationLabel(controlRemainingSeconds))" : "Observe only"
            guard hasSavedLocalAccess else { return appMode }
            return needsGUIPermissions ? "Apps \(appMode.lowercased())" : "Access on"
        case "faulted":
            return "Attention required"
        default:
            return "Stopped"
        }
    }

    private func shellController(for request: DesktopShellRequest?) -> DesktopControllerConfigStatus? {
        guard let request, !request.controllerKey.isEmpty else { return nil }
        return config.controllers?.first { $0.controllerKey == request.controllerKey }
    }

    func controllerLabel(for request: DesktopShellRequest) -> String? {
        guard let controller = shellController(for: request) else { return nil }
        if config.controllers?.count == 1,
           controller.userID == config.controllerUserID,
           controller.deviceID == config.controllerDeviceID { return nil }
        return desktopSafePreview("\(controller.userID) (\(controller.deviceID))", escapingNonASCII: true)
            .replacingOccurrences(of: "\n", with: "\\u{A}")
    }

    func shellAutoApprovalScope(_ approval: DesktopShellAutoApproval, for request: DesktopShellRequest? = nil) -> String {
        let duration = switch approval {
        case let .minutes(minutes): "for \(minutes) minutes"
        case .untilStopped: "until you revoke shell access or stop computer access"
        }
        let controller = shellController(for: request)
        let scopedToController = request?.controllerKey.isEmpty == false
        var recipients: [String] = []
        if scopedToController, controller == nil {
            recipients.append("The allowlist for this controller is unavailable.")
        } else {
            if let request, let label = controllerLabel(for: request) {
                recipients.append("Controller: \(label)")
            }
            let agents = controller?.allowedAgentNames ?? config.allowedAgentNames ?? []
            let requesters = controller?.allowedRequesterIDs ?? config.allowedRequesterIDs ?? []
            recipients += ["Agents: \(agents.joined(separator: ", "))", "Requesters: \(requesters.joined(separator: ", "))"]
        }
        let scope = scopedToController ? " for this controller" : ""
        return """
        Every shell command from all locally allowed agents and requesters\(scope) runs without asking \(duration).
        \(recipients.joined(separator: "\n"))
        Commands run with your macOS account's access, including files outside the read-only folders and the network. \
        This is never saved; restarting MindRoom asks again.
        """
    }

    var connectionTitle: String {
        if isBridgeOnline { return "Connected" }
        if helper.state == "starting" { return "Connecting…" }
        if bridge.state == "stopping" { return "Stopping…" }
        if bridge.state == "faulted" { return "Connection needs attention" }
        if helper.state == "stopped" { return "Checking connection…" }
        return hasSavedConnection ? "Connection saved · Access off" : "Not connected"
    }

    func nextSetupSection(hasAccessChanges: Bool, needsPairing: Bool = false) -> DesktopControlSection {
        if canStopBridge { return .session }
        if !hasSavedConnection || needsPairing { return .setup }
        if hasAccessChanges || !hasSavedAccess { return .access }
        if needsGUIPermissions && !hasRequiredPermissions { return .permissions }
        return .session
    }

    func accessProgress(for capability: DesktopAccessCapability, hasChanges: Bool) -> SetupStepProgress {
        if helper.state == "stopped" { return .idle("Checking…") }
        if hasChanges { return .needsAction("Unsaved changes") }
        switch capability {
        case .applications: return savedAppsLabel.map { .complete($0) } ?? .idle("None")
        case .folders: return savedFoldersLabel.map { .complete($0) } ?? .idle("None")
        case .shell: return config.shellEnabled ? .complete("Allowed") : .idle("Off")
        }
    }

    func setupProgress(
        for section: DesktopControlSection, needsPairing: Bool, hasAccessChanges: Bool
    ) -> SetupStepProgress {
        if helper.state == "stopped" { return .idle("Checking…") }
        switch section {
        case .setup:
            if needsPairing { return .needsAction("Finish setup") }
            return hasSavedConnection ? .complete("Saved") : .needsAction("Not connected")
        case .access:
            if hasAccessChanges { return .needsAction("Unsaved changes") }
            return savedAccessSummary.map { .complete($0) } ?? .needsAction("Nothing selected")
        case .permissions:
            if !needsGUIPermissions { return .idle("Not needed") }
            if hasRequiredPermissions { return .complete("Allowed") }
            let allowed = [permissions.accessibility, permissions.screenRecording].filter { $0.state == "granted" }.count
            return .needsAction(allowed == 0 ? "Not allowed" : "1 of 2 allowed")
        case .session:
            if isBridgeOnline { return .complete("Running") }
            if helper.state == "starting" { return .idle("Starting…") }
            if bridge.state == "stopping" { return .idle("Stopping…") }
            if bridge.state == "faulted" { return .needsAction("Needs attention") }
            let ready = startBlocker(isBusy: false, hasAccessChanges: hasAccessChanges, needsPairing: needsPairing) == nil
            return .idle(ready ? "Ready" : "Off")
        }
    }

    var canStopBridge: Bool {
        bridge.state != "stopped" || helper.state == "starting"
    }

    func startBlocker(isBusy: Bool, hasAccessChanges: Bool, needsPairing: Bool = false) -> DesktopStartBlocker? {
        if helper.state == "starting" { return .starting }
        if bridge.state == "faulted" { return .faulted }
        if bridge.state != "stopped" { return .running }
        if isBusy { return .busy }
        if !hasSavedConnection || needsPairing { return .setup }
        if hasAccessChanges { return .unsavedAccess }
        if !hasSavedAccess { return .noAccess }
        if needsGUIPermissions && !hasRequiredPermissions { return .permissions }
        return nil
    }

    func accessSaveAction(needsPairing: Bool = false) -> DesktopAccessSaveAction {
        if !hasSavedConnection || needsPairing { return .setup }
        return canStopBridge ? .stopAndSave : .save
    }
}
