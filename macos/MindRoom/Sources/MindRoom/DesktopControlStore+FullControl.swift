import Foundation

enum FullControlState: Equatable {
    case off
    case loadFailed
    case activating(FullControlConsentRecord)
    case enabled(FullControlConsentRecord)
    case pendingClear(FullControlConsentRecord)

    var record: FullControlConsentRecord? {
        switch self {
        case .off, .loadFailed, .activating: nil
        case let .enabled(record), let .pendingClear(record): record
        }
    }
}

extension DesktopControlStore {
    static let fullControlKeychainRequirement =
        "Full control requires the signed MindRoom release so macOS can protect your consent in Keychain."
    private static let pendingClearKey = "desktopFullControlPendingClear"

    func loadFullControlConsent() {
        // Plain preferences were not proof of consent. Purge them without migrating either value.
        defaults.removeObject(forKey: "desktopFullControlPairing")
        defaults.removeObject(forKey: "desktopFullControlAddedLoginItem")
        switch consentStore.load() {
        case let .loaded(record):
            // The preference can only withdraw consent; only a Keychain record can enable it.
            if defaults.bool(forKey: Self.pendingClearKey) {
                fullControlState = .pendingClear(record)
                finishRevokingFullControl()
            } else {
                fullControlState = .enabled(record)
            }
        case let .failed(status):
            showConsentLoadError("Could not read saved full control consent from Keychain (\(status)).")
        case .corrupted:
            showConsentLoadError("Could not read saved full control consent from Keychain: the record is invalid.")
        case .notFound:
            defaults.removeObject(forKey: Self.pendingClearKey)
        case .unavailable:
            break
        }
    }

    private func showConsentLoadError(_ message: String) {
        fullControlState = .loadFailed
        warnFullControl(
            message, recovery: "Full control is paused for this launch. Use Revoke when Keychain is available to clear saved consent."
        )
    }

    /// Revoke also turns full control off, so it stays off.
    func revokeControl() {
        perform("revoke_control", urgent: true, ignoringStoppedBridge: true)
        finishRevokingFullControl()
    }

    var fullControl: Bool { fullControlState.record != nil }
    var fullControlLoadFailed: Bool { fullControlState == .loadFailed }
    var fullControlPairing: String? { fullControlState.record?.pairingIdentity }
    var willGrantFullControl: Bool { activeFullControlConsent != nil }
    var canRevokeControl: Bool { hasFullControlConsentToRevoke || status.authority.controlAvailable }
    var canPersistFullControl: Bool { consentStore.isAvailable }

    var hasFullControlConsentToRevoke: Bool { fullControlState != .off }

    private var activeFullControlConsent: FullControlConsentRecord? {
        if case let .enabled(record) = fullControlState { return record }
        return nil
    }

    /// Turns full control on for the pairing its confirmation showed, saving the primary screen with the apps first
    /// when it is missing. A connection that changed since the confirmation is refused, never adopted.
    func turnOnFullControl(approved pairing: String) {
        guard status.matchesPairingIdentity(pairing) else {
            reportError(FullControlActivationError.pairingChanged)
            return
        }
        guard canPersistFullControl else {
            showConsentSaveError(FullControlConsentStoreError.unavailable)
            return
        }
        if case .pendingClear = fullControlState { return }
        let needsScreen = !status.savedAppIDs.contains("primary-screen")
        guard !isBusy, !needsScreen || !hasAccessChanges else { return }
        let record = FullControlConsentRecord(
            pairingIdentity: pairing,
            addedLoginItem: fullControlState.record?.addedLoginItem == true || (!needsScreen && !loginItem.isEnabled())
        )
        do { try consentStore.save(record) } catch {
            showConsentSaveError(error)
            return
        }
        defaults.removeObject(forKey: Self.pendingClearKey)
        warnFullControl(nil)
        reportError(nil)
        guard needsScreen else {
            activateFullControl(status, record: record)
            return
        }
        fullControlState = .activating(record)
        selectedAppIDs.insert("primary-screen")
        saveAllowedApplications(shouldSend: { [weak self] stopped in
            guard let self, case .activating = self.fullControlState else { return false }
            if let stopped, !stopped.matchesPairingIdentity(pairing) {
                throw FullControlActivationError.pairingChanged
            }
            return true
        }, onFailure: { [weak self] in self?.rollbackFullControlActivation() }) { [weak self] saved in
            guard let self, case let .activating(record) = self.fullControlState else { return }
            guard self.fullControlApplies(to: saved, consent: record) else {
                self.reportError(FullControlActivationError.pairingChanged)
                self.rollbackFullControlActivation()
                return
            }
            self.activateFullControl(saved, record: record)
        }
    }

    private func rollbackFullControlActivation() {
        guard case .activating = fullControlState else { return }
        let originalError = errorMessage
        if let clearError = clearFullControlConsent() {
            reportError(nil)
            showConsentClearError(originalError.map { "\($0) \(clearError)" } ?? clearError)
        }
    }

    /// At launch, full control starts access by itself, so it survives app restarts and reboots.
    func refreshAtLaunch() {
        perform("status", completion: { [weak self] result in
            guard let self, let consent = self.activeFullControlConsent, let saved = try? Self.responseStatus(result) else { return }
            if self.fullControlApplies(to: saved, consent: consent) {
                self.applyFullControl(saved, consent: consent)
            } else if saved.helper.state != "stopped" {
                self.turnOffFullControl()
            }
        })
    }

    /// Full control belongs to one pairing whose saved apps include the primary screen, which starts the GUI.
    private func fullControlApplies(to status: DesktopStatus, consent: FullControlConsentRecord) -> Bool {
        status.matchesPairingIdentity(consent.pairingIdentity) && status.savedAppIDs.contains("primary-screen")
    }

    private func activateFullControl(_ saved: DesktopStatus, record: FullControlConsentRecord) {
        fullControlState = .enabled(record)
        applyFullControl(saved, consent: record)
    }

    private func showConsentSaveError(_ error: Error) {
        switch error {
        case FullControlConsentStoreError.unavailable:
            reportError(
                Self.fullControlKeychainRequirement, recovery: "Use the signed MindRoom release and make sure your macOS Keychain is available."
            )
        case let FullControlConsentStoreError.storageFailure(status):
            reportError(
                "Could not save full control consent in Keychain (\(status)).", recovery: "Check that Keychain is unlocked, then try again."
            )
        default:
            reportError("Could not save full control consent in Keychain.", recovery: error.localizedDescription)
        }
    }

    private func applyFullControl(_ saved: DesktopStatus, consent: FullControlConsentRecord) {
        if saved.isBridgeOnline {
            grantFullControl()
        } else if saved.startBlocker(isBusy: false, hasAccessChanges: false) == nil {
            perform("start", urgent: true, shouldSend: { [weak self] _ in
                self?.hasActiveFullControl(consent.pairingIdentity) == true
            })
        }
        if !loginItem.isEnabled() {
            if !consent.addedLoginItem {
                // Record ownership before enabling a login item that revocation should remove later.
                let updated = FullControlConsentRecord(pairingIdentity: consent.pairingIdentity, addedLoginItem: true)
                do { try consentStore.save(updated) } catch {
                    loginItemNeedsApproval = true
                    showConsentSaveError(error)
                    return
                }
                fullControlState = .enabled(updated)
            }
            try? loginItem.setEnabled(true)
        }
        loginItemNeedsApproval = !loginItem.isEnabled()
    }

    /// The bridge keeps control only while it runs, so every start for this pairing is followed by a new grant.
    func followFullControl(bridgeCameOnline: Bool) {
        guard let consent = activeFullControlConsent, status.helper.state != "stopped" else { return }
        if !fullControlApplies(to: status, consent: consent) {
            turnOffFullControl()
        } else if bridgeCameOnline {
            grantFullControl()
        }
    }

    private func hasActiveFullControl(_ pairing: String) -> Bool {
        activeFullControlConsent?.pairingIdentity.isExactly(pairing) == true
    }

    /// A withdrawal can overtake a grant still waiting in the helper, so a grant that lands after
    /// full control was turned off, or moved to another pairing, is revoked again.
    private func grantFullControl() {
        guard let pairing = activeFullControlConsent?.pairingIdentity else { return }
        perform(
            "grant_control", parameters: ["until_revoked": true, "scope": "computer"], urgent: true,
            shouldSend: { [weak self] _ in self?.hasActiveFullControl(pairing) == true },
            completion: { [weak self] _ in
                if let self, !self.hasActiveFullControl(pairing) { self.revokeQuietly() }
            }
        )
    }

    /// Turning it off forgets it and revokes, even while a grant is still on its way.
    func turnOffFullControl() {
        revokeQuietly()
        finishRevokingFullControl()
    }

    private func finishRevokingFullControl() {
        guard hasFullControlConsentToRevoke else { return }
        if let clearError = clearFullControlConsent() { showConsentClearError(clearError) }
    }

    private func clearFullControlConsent() -> String? {
        let previous: FullControlConsentRecord?
        if case let .activating(record) = fullControlState {
            previous = record
            discardAppSelectionChanges()
        } else {
            previous = fullControlState.record
        }
        loginItemNeedsApproval = false
        do {
            try consentStore.clear()
        } catch {
            defaults.set(true, forKey: Self.pendingClearKey)
            if let previous { fullControlState = .pendingClear(previous) }
            if case let FullControlConsentStoreError.storageFailure(status) = error {
                return "Could not remove full control consent from Keychain (\(status))."
            }
            if case FullControlConsentStoreError.unavailable = error {
                return "Could not remove full control consent because Keychain access was denied."
            }
            return "Could not remove full control consent from Keychain: \(error.localizedDescription)"
        }
        defaults.removeObject(forKey: Self.pendingClearKey)
        fullControlState = .off
        warnFullControl(nil)
        if previous?.addedLoginItem == true { try? loginItem.setEnabled(false) }
        return nil
    }

    private func showConsentClearError(_ message: String) {
        warnFullControl(message, recovery: "Use Revoke to retry removing saved consent when Keychain is available.")
    }

    /// Always sent, because the published status can lag behind a grant; only a stopped bridge, with nothing
    /// to revoke, stays silent. Any other failure is shown so the user can retry or stop access.
    private func revokeQuietly() {
        Task {
            do {
                _ = try await request("revoke_control", [:], .seconds(35))
            } catch {
                reportError(error, ignoringStoppedBridge: true)
            }
        }
    }
}

private enum FullControlActivationError: LocalizedError {
    case pairingChanged

    var errorDescription: String? {
        "The connection changed, so full control was not turned on. Review it and try again."
    }
}
