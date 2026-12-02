import Foundation
import Security

struct FullControlConsentRecord: Codable, Equatable {
    static let currentVersion = 1
    let version: Int
    let pairingIdentity: String
    let addedLoginItem: Bool

    init(version: Int = Self.currentVersion, pairingIdentity: String, addedLoginItem: Bool) {
        self.version = version
        self.pairingIdentity = pairingIdentity
        self.addedLoginItem = addedLoginItem
    }
}

enum FullControlConsentLoadResult: Equatable {
    case loaded(FullControlConsentRecord), notFound, unavailable, corrupted, failed(OSStatus)
}

enum FullControlConsentStoreError: Error, Equatable {
    case unavailable, storageFailure(OSStatus)
}

protocol FullControlConsentStore {
    var isAvailable: Bool { get }
    func load() -> FullControlConsentLoadResult
    func save(_ record: FullControlConsentRecord) throws
    func clear() throws
}

struct KeychainSecItemClient {
    var resolveAccessGroup: () -> String? = Self.signingAccessGroup
    var copyMatching: (CFDictionary, UnsafeMutablePointer<CFTypeRef?>?) -> OSStatus = SecItemCopyMatching
    var add: (CFDictionary) -> OSStatus = { SecItemAdd($0, nil) }
    var update: (CFDictionary, CFDictionary) -> OSStatus = SecItemUpdate
    var delete: (CFDictionary) -> OSStatus = SecItemDelete

    private static func signingAccessGroup() -> String? {
        var code: SecCode?
        var staticCode: SecStaticCode?
        var info: CFDictionary?
        guard SecCodeCopySelf(SecCSFlags(), &code) == errSecSuccess, let code,
              SecCodeCopyStaticCode(code, SecCSFlags(), &staticCode) == errSecSuccess, let staticCode,
              SecCodeCopySigningInformation(staticCode, SecCSFlags(rawValue: kSecCSSigningInformation), &info) == errSecSuccess
        else { return nil }
        let entitlements = (info as? [String: Any])?[kSecCodeInfoEntitlementsDict as String] as? [String: Any]
        return accessGroup(entitlements: entitlements, bundleID: Bundle.main.bundleIdentifier)
    }

    static func accessGroup(entitlements: [String: Any]?, bundleID: String?) -> String? {
        guard let bundleID, !bundleID.isEmpty,
              let appID = entitlements?["com.apple.application-identifier"] as? String,
              !appID.contains("*"), appID.hasSuffix(".\(bundleID)"), appID.count > bundleID.count + 1,
              let groups = entitlements?["keychain-access-groups"] as? [String], groups.contains(appID)
        else { return nil }
        return appID
    }
}

struct KeychainFullControlConsentStore: FullControlConsentStore {
    private let client: KeychainSecItemClient
    private let accessGroup: String?

    init(client: KeychainSecItemClient = KeychainSecItemClient()) {
        self.client = client
        accessGroup = client.resolveAccessGroup()
    }

    var isAvailable: Bool { accessGroup != nil }

    private var baseQuery: [String: Any]? {
        guard let accessGroup else { return nil }
        return [
            kSecClass as String: kSecClassGenericPassword,
            // Never fall back to the legacy login Keychain, which does not enforce access groups.
            kSecUseDataProtectionKeychain as String: true,
            kSecAttrAccessGroup as String: accessGroup,
            kSecAttrService as String: "chat.mindroom.menubar.full-control",
            kSecAttrAccount as String: "consent",
            kSecAttrSynchronizable as String: false,
        ]
    }

    func load() -> FullControlConsentLoadResult {
        guard var query = baseQuery else { return .unavailable }
        query[kSecReturnData as String] = true
        query[kSecMatchLimit as String] = kSecMatchLimitOne
        var result: CFTypeRef?
        switch client.copyMatching(query as CFDictionary, &result) {
        case errSecItemNotFound: return .notFound
        case errSecMissingEntitlement: return .unavailable
        case errSecSuccess:
            guard let data = result as? Data,
                  let record = try? JSONDecoder().decode(FullControlConsentRecord.self, from: data),
                  record.version == FullControlConsentRecord.currentVersion, !record.pairingIdentity.isEmpty
            else { return .corrupted }
            return .loaded(record)
        case let status: return .failed(status)
        }
    }

    func save(_ record: FullControlConsentRecord) throws {
        guard let query = baseQuery else { throw FullControlConsentStoreError.unavailable }
        let attributes: [String: Any] = [
            kSecValueData as String: try JSONEncoder().encode(record),
            kSecAttrAccessible as String: kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly,
            kSecAttrLabel as String: "MindRoom Full Control Consent",
        ]
        var status = client.update(query as CFDictionary, attributes as CFDictionary)
        if status == errSecItemNotFound {
            status = client.add(query.merging(attributes) { _, value in value } as CFDictionary)
            if status == errSecDuplicateItem {
                status = client.update(query as CFDictionary, attributes as CFDictionary)
            }
        }
        try checkStorageStatus(status)
    }

    func clear() throws {
        guard let query = baseQuery else { throw FullControlConsentStoreError.unavailable }
        let status = client.delete(query as CFDictionary)
        if status != errSecItemNotFound { try checkStorageStatus(status) }
    }

    private func checkStorageStatus(_ status: OSStatus) throws {
        switch status {
        case errSecSuccess: break
        case errSecMissingEntitlement: throw FullControlConsentStoreError.unavailable
        default: throw FullControlConsentStoreError.storageFailure(status)
        }
    }
}
