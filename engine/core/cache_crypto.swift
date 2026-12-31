// Native Apple Silicon cache cryptography backend:
//   - AES-256-GCM (CryptoKit, hardware-accelerated on Apple Silicon)
//   - HKDF-SHA384 & HMAC-SHA384 (CNSA 2.0-aligned)
//   - macOS Keychain key custody (Security.framework, ThisDeviceOnly)
// Zero third-party dependencies. Exposes C ABI declared in engine/core/cache_crypto.h.

import Foundation
import CryptoKit
import Security

private final class CryptoContext {
    let masterKey: SymmetricKey
    private let lock = NSLock()
    private var subkeys: [String: SymmetricKey] = [:]

    init(masterKey: SymmetricKey) {
        self.masterKey = masterKey
    }

    func subkey(for domain: String) -> SymmetricKey {
        lock.lock()
        defer { lock.unlock() }
        if let cached = subkeys[domain] {
            return cached
        }
        let info = Data(domain.utf8)
        let derived = HKDF<SHA384>.deriveKey(
            inputKeyMaterial: masterKey,
            info: info,
            outputByteCount: 32
        )
        subkeys[domain] = derived
        return derived
    }
}

private func writeErr(_ errBuf: UnsafeMutablePointer<CChar>?, _ errCap: Int, _ msg: String) {
    guard let errBuf = errBuf, errCap > 0 else { return }
    msg.withCString { cstr in
        strncpy(errBuf, cstr, errCap - 1)
        errBuf[errCap - 1] = 0
    }
}

private func loadOrCreateKeychainKey(service: String, account: String) throws -> SymmetricKey {
    // 1. Try to read existing key from macOS Keychain.
    let query: [String: Any] = [
        kSecClass as String: kSecClassGenericPassword,
        kSecAttrService as String: service,
        kSecAttrAccount as String: account,
        kSecReturnData as String: true,
        kSecMatchLimit as String: kSecMatchLimitOne,
    ]
    var item: CFTypeRef?
    let status = SecItemCopyMatching(query as CFDictionary, &item)
    if status == errSecSuccess, let data = item as? Data, data.count == 32 {
        return SymmetricKey(data: data)
    }
    if status != errSecItemNotFound {
        let desc = (SecCopyErrorMessageString(status, nil) as String?) ?? "OSStatus \(status)"
        throw NSError(domain: "DankAttnKeychain", code: Int(status), userInfo: [
            NSLocalizedDescriptionKey: "Keychain read failed (\(desc)). Unlock login keychain or opt out with ssd_cache.encrypt = false / DANKATTN_CACHE_ENCRYPT=0."
        ])
    }

    // 2. Generate a fresh 256-bit key and store it on-device (never synced to iCloud).
    let key = SymmetricKey(size: .bits256)
    let keyData = key.withUnsafeBytes { Data($0) }
    let addQuery: [String: Any] = [
        kSecClass as String: kSecClassGenericPassword,
        kSecAttrService as String: service,
        kSecAttrAccount as String: account,
        kSecAttrLabel as String: "DankAttn SSD Cache Master Key",
        kSecAttrAccessible as String: kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly,
        kSecAttrSynchronizable as String: false,
        kSecValueData as String: keyData,
    ]
    let addStatus = SecItemAdd(addQuery as CFDictionary, nil)
    if addStatus == errSecSuccess {
        return key
    }
    if addStatus == errSecDuplicateItem {
        // Race with another startup: re-read.
        var retryItem: CFTypeRef?
        let retryStatus = SecItemCopyMatching(query as CFDictionary, &retryItem)
        if retryStatus == errSecSuccess, let data = retryItem as? Data, data.count == 32 {
            return SymmetricKey(data: data)
        }
    }
    let desc = (SecCopyErrorMessageString(addStatus, nil) as String?) ?? "OSStatus \(addStatus)"
    throw NSError(domain: "DankAttnKeychain", code: Int(addStatus), userInfo: [
        NSLocalizedDescriptionKey: "Keychain store failed (\(desc)). Unlock login keychain or opt out with ssd_cache.encrypt = false / DANKATTN_CACHE_ENCRYPT=0."
    ])
}

@_cdecl("dankattn_crypto_init_keychain")
public func dankattn_crypto_init_keychain(
    _ servicePtr: UnsafePointer<CChar>?,
    _ accountPtr: UnsafePointer<CChar>?,
    _ errBuf: UnsafeMutablePointer<CChar>?,
    _ errCap: Int
) -> UnsafeMutableRawPointer? {
    let service = servicePtr.map { String(cString: $0) } ?? "com.dankattn.cache"
    let account = accountPtr.map { String(cString: $0) } ?? "ssd-cache-master-v1"
    do {
        let key = try loadOrCreateKeychainKey(service: service, account: account)
        let ctx = CryptoContext(masterKey: key)
        return Unmanaged.passRetained(ctx).toOpaque()
    } catch {
        writeErr(errBuf, errCap, error.localizedDescription)
        return nil
    }
}

@_cdecl("dankattn_crypto_init_ephemeral")
public func dankattn_crypto_init_ephemeral(
    _ errBuf: UnsafeMutablePointer<CChar>?,
    _ errCap: Int
) -> UnsafeMutableRawPointer? {
    let key = SymmetricKey(size: .bits256)
    let ctx = CryptoContext(masterKey: key)
    return Unmanaged.passRetained(ctx).toOpaque()
}

@_cdecl("dankattn_crypto_init_raw")
public func dankattn_crypto_init_raw(
    _ keyPtr: UnsafePointer<UInt8>?,
    _ errBuf: UnsafeMutablePointer<CChar>?,
    _ errCap: Int
) -> UnsafeMutableRawPointer? {
    guard let keyPtr = keyPtr else {
        writeErr(errBuf, errCap, "null key pointer")
        return nil
    }
    let data = Data(bytes: keyPtr, count: 32)
    let ctx = CryptoContext(masterKey: SymmetricKey(data: data))
    return Unmanaged.passRetained(ctx).toOpaque()
}

@_cdecl("dankattn_crypto_free")
public func dankattn_crypto_free(_ ptr: UnsafeMutableRawPointer?) {
    guard let ptr = ptr else { return }
    Unmanaged<CryptoContext>.fromOpaque(ptr).release()
}

@_cdecl("dankattn_crypto_key_fp")
public func dankattn_crypto_key_fp(
    _ ptr: UnsafeRawPointer?,
    _ outFp: UnsafeMutablePointer<UInt8>?
) -> Int32 {
    guard let ptr = ptr, let outFp = outFp else { return -1 }
    let ctx = Unmanaged<CryptoContext>.fromOpaque(ptr).takeUnretainedValue()
    let derived = HKDF<SHA384>.deriveKey(
        inputKeyMaterial: ctx.masterKey,
        info: Data("dankattn/v1/dir-fp".utf8),
        outputByteCount: 8
    )
    derived.withUnsafeBytes { raw in
        if let base = raw.baseAddress {
            memcpy(outFp, base, 8)
        }
    }
    return 0
}

@_cdecl("dankattn_crypto_seal")
public func dankattn_crypto_seal(
    _ ptr: UnsafeRawPointer?,
    _ domainPtr: UnsafePointer<CChar>?,
    _ aadPtr: UnsafePointer<UInt8>?, _ aadLen: Int,
    _ ptPtr: UnsafePointer<UInt8>?, _ ptLen: Int,
    _ outPtr: UnsafeMutablePointer<UInt8>?, _ outCap: Int,
    _ outLen: UnsafeMutablePointer<Int>?
) -> Int32 {
    guard let ptr = ptr, let domainPtr = domainPtr, let outPtr = outPtr, let outLen = outLen else {
        return -1
    }
    guard ptLen >= 0, aadLen >= 0, outCap >= ptLen + 28 else { return -2 }
    let ctx = Unmanaged<CryptoContext>.fromOpaque(ptr).takeUnretainedValue()
    let key = ctx.subkey(for: String(cString: domainPtr))
    let pt = (ptLen > 0 && ptPtr != nil) ? Data(bytesNoCopy: UnsafeMutableRawPointer(mutating: ptPtr!), count: ptLen, deallocator: .none) : Data()
    let aad = (aadLen > 0 && aadPtr != nil) ? Data(bytesNoCopy: UnsafeMutableRawPointer(mutating: aadPtr!), count: aadLen, deallocator: .none) : Data()

    do {
        let sealed: AES.GCM.SealedBox
        if aad.isEmpty {
            sealed = try AES.GCM.seal(pt, using: key)
        } else {
            sealed = try AES.GCM.seal(pt, using: key, authenticating: aad)
        }
        guard let combined = sealed.combined, combined.count == ptLen + 28 else { return -3 }
        combined.withUnsafeBytes { raw in
            if let base = raw.baseAddress {
                memcpy(outPtr, base, combined.count)
            }
        }
        outLen.pointee = combined.count
        return 0
    } catch {
        return -4
    }
}

@_cdecl("dankattn_crypto_open")
public func dankattn_crypto_open(
    _ ptr: UnsafeRawPointer?,
    _ domainPtr: UnsafePointer<CChar>?,
    _ aadPtr: UnsafePointer<UInt8>?, _ aadLen: Int,
    _ sealedPtr: UnsafePointer<UInt8>?, _ sealedLen: Int,
    _ outPtr: UnsafeMutablePointer<UInt8>?, _ outCap: Int,
    _ outLen: UnsafeMutablePointer<Int>?
) -> Int32 {
    guard let ptr = ptr, let domainPtr = domainPtr, let sealedPtr = sealedPtr, let outLen = outLen else {
        return -1
    }
    guard sealedLen >= 28, aadLen >= 0 else { return -2 }
    let ptLen = sealedLen - 28
    guard outCap >= ptLen else { return -2 }
    let ctx = Unmanaged<CryptoContext>.fromOpaque(ptr).takeUnretainedValue()
    let key = ctx.subkey(for: String(cString: domainPtr))
    let combined = Data(bytesNoCopy: UnsafeMutableRawPointer(mutating: sealedPtr), count: sealedLen, deallocator: .none)
    let aad = (aadLen > 0 && aadPtr != nil) ? Data(bytesNoCopy: UnsafeMutableRawPointer(mutating: aadPtr!), count: aadLen, deallocator: .none) : Data()

    do {
        let box = try AES.GCM.SealedBox(combined: combined)
        let plain: Data
        if aad.isEmpty {
            plain = try AES.GCM.open(box, using: key)
        } else {
            plain = try AES.GCM.open(box, using: key, authenticating: aad)
        }
        guard plain.count == ptLen else { return -3 }
        if ptLen > 0, let outPtr = outPtr {
            plain.withUnsafeBytes { raw in
                if let base = raw.baseAddress {
                    memcpy(outPtr, base, ptLen)
                }
            }
        }
        outLen.pointee = ptLen
        return 0
    } catch {
        return -4
    }
}

@_cdecl("dankattn_crypto_hmac_sha384")
public func dankattn_crypto_hmac_sha384(
    _ ptr: UnsafeRawPointer?,
    _ domainPtr: UnsafePointer<CChar>?,
    _ dataPtr: UnsafePointer<UInt8>?, _ dataLen: Int,
    _ outMac: UnsafeMutablePointer<UInt8>?
) -> Int32 {
    guard let ptr = ptr, let domainPtr = domainPtr, let outMac = outMac, dataLen >= 0 else {
        return -1
    }
    let ctx = Unmanaged<CryptoContext>.fromOpaque(ptr).takeUnretainedValue()
    let key = ctx.subkey(for: String(cString: domainPtr))
    let data = (dataLen > 0 && dataPtr != nil) ? Data(bytesNoCopy: UnsafeMutableRawPointer(mutating: dataPtr!), count: dataLen, deallocator: .none) : Data()
    let mac = HMAC<SHA384>.authenticationCode(for: data, using: key)
    mac.withUnsafeBytes { raw in
        if let base = raw.baseAddress {
            memcpy(outMac, base, 48)
        }
    }
    return 0
}
