import XCTest
@testable import Companion

final class LocalTransportTests: XCTestCase {
  func testBackendEnvironmentExcludesInheritedSecretsAndModuleOverrides() {
    let env = LocalTransport.environment(from: [
      "LVC_TOKEN": "private", "EXAMPLE_SECRET": "private", "PYTHONPATH": "/unexpected",
      "HTTP_PROXY": "private", "LVC_DATA": "/data", "CODEX_HOME": "/profile",
    ], root: URL(fileURLWithPath: "/workspace"))
    XCTAssertFalse(env.values.contains("private"))
    XCTAssertEqual(env["LVC_DATA"], "/data")
    XCTAssertEqual(env["CODEX_HOME"], "/profile")
    XCTAssertEqual(env["PYTHONPATH"], "/workspace/backend")
  }

  func testLocalTransportDoesNotShareOrPersistSessionData() {
    let session = LocalTransport.session()
    defer { session.invalidateAndCancel() }
    XCTAssertNil(session.configuration.urlCache)
    XCTAssertNil(session.configuration.httpCookieStorage)
    XCTAssertNil(session.configuration.urlCredentialStorage)
  }

  func testComposerLimitsMatchUnicodeAndSerializedProtocolLimits() {
    XCTAssertTrue(LocalTransport.fitsMessage(String(repeating: "안", count: 16_000)))
    XCTAssertFalse(LocalTransport.fitsMessage(String(repeating: "한", count: 16_001)))
    XCTAssertFalse(LocalTransport.fitsMessage(String(repeating: "\n", count: 12_000)))
    XCTAssertFalse(LocalTransport.fitsMessage(String(repeating: "🇯🇵", count: 9_000)))
  }
}
