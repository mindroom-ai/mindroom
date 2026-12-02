import Security
import XCTest
@testable import MindRoom

final class FullControlConsentStoreTests: XCTestCase {
    private let bundleID = "chat.mindroom.menubar"
    private let group = "TEAMID1234.chat.mindroom.menubar"
    private let consent = FullControlConsentRecord(pairingIdentity: "pairing", addedLoginItem: true)

    private var baseQuery: [String: Any] {
        [
            kSecClass as String: kSecClassGenericPassword,
            kSecUseDataProtectionKeychain as String: true,
            kSecAttrAccessGroup as String: group,
            kSecAttrService as String: "chat.mindroom.menubar.full-control",
            kSecAttrAccount as String: "consent",
            kSecAttrSynchronizable as String: false,
        ]
    }

    func testLoadQueriesTheCachedAppAccessGroupInTheDataProtectionKeychain() throws {
        let data = try JSONEncoder().encode(consent)
        var query = baseQuery
        query[kSecReturnData as String] = true
        query[kSecMatchLimit as String] = kSecMatchLimitOne
        var resolutions = 0
        let store = KeychainFullControlConsentStore(client: KeychainSecItemClient(
            resolveAccessGroup: {
                resolutions += 1
                return self.group
            }, copyMatching: { actual, result in
                XCTAssertEqual(actual as NSDictionary, query as NSDictionary)
                result?.pointee = data as CFData
                return errSecSuccess
            }
        ))
        XCTAssertTrue(store.isAvailable)
        XCTAssertEqual(store.load(), .loaded(consent))
        XCTAssertEqual(resolutions, 1)
    }

    func testLoadStatusAndInvalidRecordMapping() throws {
        let invalidRecords = [
            Data("not JSON".utf8),
            try JSONEncoder().encode(FullControlConsentRecord(version: 2, pairingIdentity: "pairing", addedLoginItem: true)),
            try JSONEncoder().encode(FullControlConsentRecord(pairingIdentity: "", addedLoginItem: true)),
        ]
        let cases: [(OSStatus, Data?, FullControlConsentLoadResult)] = [
            (errSecItemNotFound, nil, .notFound), (errSecMissingEntitlement, nil, .unavailable),
            (errSecNotAvailable, nil, .failed(errSecNotAvailable)), (errSecAuthFailed, nil, .failed(errSecAuthFailed)),
            (errSecSuccess, nil, .corrupted),
        ] + invalidRecords.map { (errSecSuccess, $0, .corrupted) }
        for (status, data, expected) in cases {
            let store = KeychainFullControlConsentStore(client: KeychainSecItemClient(
                resolveAccessGroup: { self.group }, copyMatching: { _, result in
                    result?.pointee = data.map { $0 as CFData }
                    return status
                }
            ))
            XCTAssertEqual(store.load(), expected)
        }
    }

    func testSaveUpdatesThenAddsAndRetriesUpdateOnDuplicateItem() throws {
        for (firstUpdate, addStatus, expected) in [
            (errSecSuccess, errSecSuccess, ["update"]),
            (errSecItemNotFound, errSecSuccess, ["update", "add"]),
            (errSecItemNotFound, errSecDuplicateItem, ["update", "add", "update"]),
        ] {
            var calls: [String] = []
            var valueAttributes: [String: Any] = [:]
            let store = KeychainFullControlConsentStore(client: KeychainSecItemClient(
                resolveAccessGroup: { self.group },
                add: { item in
                    calls.append("add")
                    let expectedItem = self.baseQuery.merging(valueAttributes) { _, value in value }
                    XCTAssertEqual(item as NSDictionary, expectedItem as NSDictionary)
                    return addStatus
                },
                update: { query, attributes in
                    calls.append("update")
                    XCTAssertEqual(query as NSDictionary, self.baseQuery as NSDictionary)
                    let values = attributes as NSDictionary
                    let data = values[kSecValueData as String] as? Data
                    XCTAssertEqual(data.flatMap { try? JSONDecoder().decode(FullControlConsentRecord.self, from: $0) }, self.consent)
                    valueAttributes = [
                        kSecValueData as String: data ?? Data(),
                        kSecAttrAccessible as String: kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly,
                        kSecAttrLabel as String: "MindRoom Full Control Consent",
                    ]
                    XCTAssertEqual(values, valueAttributes as NSDictionary, "Update values must not include identity keys")
                    return calls.count == 1 ? firstUpdate : errSecSuccess
                }
            ))
            try store.save(consent)
            XCTAssertEqual(calls, expected)
        }
    }

    func testSaveAndClearErrorsAreMappedAndClearIsIdempotent() throws {
        let cases: [(OSStatus, FullControlConsentStoreError?)] = [
            (errSecSuccess, nil), (errSecItemNotFound, nil), (errSecNotAvailable, .storageFailure(errSecNotAvailable)),
            (errSecMissingEntitlement, .unavailable), (errSecAuthFailed, .storageFailure(errSecAuthFailed)),
        ]
        for (status, expected) in cases {
            let store = KeychainFullControlConsentStore(client: KeychainSecItemClient(
                resolveAccessGroup: { self.group }, update: { _, _ in status }, delete: { query in
                    XCTAssertEqual(query as NSDictionary, self.baseQuery as NSDictionary)
                    return status
                }
            ))
            if let expected {
                XCTAssertThrowsError(try store.save(consent)) { XCTAssertEqual($0 as? FullControlConsentStoreError, expected) }
                XCTAssertThrowsError(try store.clear()) { XCTAssertEqual($0 as? FullControlConsentStoreError, expected) }
            } else {
                try store.clear()
            }
        }
    }

    func testResolverRequiresAConcreteAppIdentifierExplicitlyInTheAccessGroups() {
        func resolve(_ appID: String?, _ groups: [String]?, bundle: String? = "chat.mindroom.menubar") -> String? {
            var entitlements: [String: Any] = [:]
            entitlements["com.apple.application-identifier"] = appID
            entitlements["keychain-access-groups"] = groups
            return KeychainSecItemClient.accessGroup(entitlements: entitlements, bundleID: bundle)
        }
        XCTAssertEqual(resolve(group, ["TEAMID1234.*", group]), group)
        XCTAssertNil(resolve(nil, [group]))
        XCTAssertNil(resolve(group, nil))
        XCTAssertNil(resolve(group, ["TEAMID1234.*"]))
        XCTAssertNil(resolve("*.\(bundleID)", ["*.\(bundleID)"]))
        XCTAssertNil(resolve(".\(bundleID)", [".\(bundleID)"]))
        XCTAssertNil(resolve(group, [group], bundle: "chat.mindroom.desktophelper"))
        XCTAssertNil(resolve(group, [group], bundle: nil))
        XCTAssertNil(resolve(group, [group], bundle: ""))
    }

    func testUnprofiledTestBinaryFailsClosedInTheRealKeychainStore() {
        let store = KeychainFullControlConsentStore()
        XCTAssertFalse(store.isAvailable)
        XCTAssertEqual(store.load(), .unavailable)
        XCTAssertThrowsError(try store.save(consent)) {
            XCTAssertEqual($0 as? FullControlConsentStoreError, .unavailable)
        }
        XCTAssertThrowsError(try store.clear()) {
            XCTAssertEqual($0 as? FullControlConsentStoreError, .unavailable)
        }
    }
}
