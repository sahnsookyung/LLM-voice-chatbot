import Foundation

/// Only the local backend receives the per-launch secret, through its stdin pipe.
enum LocalTransport {
  static func fitsMessage(_ text: String) -> Bool {
    guard text.unicodeScalars.count <= 16_000,
      let data = try? JSONSerialization.data(withJSONObject: ["type": "text", "text": text, "speak": false]),
      let raw = String(data: data, encoding: .utf8) else { return false }
    return raw.unicodeScalars.count <= 20_000 && data.count <= 65_536
  }

  static func environment(from source: [String: String], root: URL) -> [String: String] {
    let allowed = [
      "PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "LC_CTYPE", "USER", "LOGNAME", "TZ",
      "CODEX_HOME", "LVC_DATA", "LVC_DISABLE_PREFIX_CACHE",
    ]
    var env = source.filter { allowed.contains($0.key) }
    env["LVC_ROOT"] = root.path
    env["PYTHONPATH"] = root.appendingPathComponent("backend").path
    env["PYTHONUNBUFFERED"] = "1"
    return env
  }

  static func session() -> URLSession {
    let config = URLSessionConfiguration.ephemeral
    config.urlCache = nil
    config.httpCookieStorage = nil
    config.urlCredentialStorage = nil
    config.connectionProxyDictionary = [:]
    return URLSession(configuration: config, delegate: NoRedirects(), delegateQueue: nil)
  }

  private final class NoRedirects: NSObject, URLSessionTaskDelegate {
    func urlSession(
      _ session: URLSession, task: URLSessionTask,
      willPerformHTTPRedirection response: HTTPURLResponse, newRequest request: URLRequest,
      completionHandler: @escaping (URLRequest?) -> Void
    ) {
      completionHandler(nil)
    }
  }
}
