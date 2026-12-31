# Security

Please report security problems privately, not in a public issue:
[open a private advisory](https://github.com/Dankpaws/DankAttn/security/advisories/new).

Things worth reporting include anything in `install.sh`, `update.sh` or `dankattn pull` that could run or fetch
something other than what it says; a way for a request to the server to read or write files, run code, or reach
the network beyond what the request asked for; and a way for a pack or model file to do the same when loaded.

You'll get a reply within a few days. Fixes ship in the next release, and the advisory is published with it,
crediting you unless you'd rather not be named.

Only the latest release and `main` get fixes.

## At-rest SSD cache encryption

DankAttn encrypts persistent NemoChonk SSD KV caches (`DANKATTN_NC_KV_DIR`) and ephemeral `HY4_KV_PAGER` spill files **on by default** using CNSA 2.0-aligned primitives via Apple CryptoKit:

- **Cipher:** AES-256-GCM (256-bit key, random 96-bit nonce per object, 128-bit authentication tag)
- **Key derivation & keyed filenames:** HKDF-SHA384 and HMAC-SHA384
- **Key custody (macOS):** Persistent 256-bit master key stored in macOS Keychain (`service="com.dankattn.cache"`, `account="ssd-cache-master-v1"`, `kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly`, never synced to iCloud). `HY4_KV_PAGER` uses a fresh ephemeral 256-bit RAM key per process launch.
- **Core dumps:** Engines call `setrlimit(RLIMIT_CORE, {0, 0})` on startup so crashes do not dump process RAM to `/cores`.
- **Fail closed:** If encryption is enabled and Keychain access fails, DankAttn refuses to fall back to plaintext cache writes. Corrupt or wrong-key cache pages degrade cleanly to a cache miss (re-prefill).

**Opting out:** Set `encrypt = false` under `[models.<name>.ssd_cache]` in `dankattn.toml`, or set `DANKATTN_CACHE_ENCRYPT=0` in the environment.

**Honest scope:** At-rest cache encryption protects cache files on SSD, external drives, backups, and against other non-root local users. It does not protect against `root` or live process-memory reads on an unlocked host. Legacy `.q4p`/`.hy4p`/`.inkp`/`.e5p` prefix-cache snapshots remain unencrypted unless disabled (`DANKATTN_PCACHE=0`).
