import AppKit
import Foundation

// Run the native client against a fresh demo backend without opening the microphone.
@main struct LocalSessionCheck {
  @MainActor static func waitFor(_ label: String, _ ready: () -> Bool) async throws {
    for _ in 0..<300 {
      if ready() { print("PASS", label); return }
      try await Task.sleep(for: .milliseconds(50))
    }
    print("FAIL", label)
    throw URLError(.timedOut)
  }

  @MainActor static func main() async throws {
    guard CommandLine.arguments.dropFirst() == ["--demo"] else { throw URLError(.badURL) }
    let files = FileManager.default
    let workspace = URL(fileURLWithPath: files.currentDirectoryPath)
    let root = files.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try files.createDirectory(at: root, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
    defer { try? files.removeItem(at: root) }
    try files.createDirectory(at: root.appendingPathComponent(".runtime"), withIntermediateDirectories: false)
    for path in [".venv", "backend", "characters", "voices"] {
      try files.createSymbolicLink(at: root.appendingPathComponent(path), withDestinationURL: workspace.appendingPathComponent(path))
    }
    for (name, path) in [("LVC_ROOT", root.path), ("LVC_DATA", root.path + "/data"), ("CODEX_HOME", root.path + "/codex")] {
      guard setenv(name, path, 1) == 0, ProcessInfo.processInfo.environment[name] == path else {
        throw URLError(.cannotCreateFile)
      }
    }
    _ = NSApplication.shared
    let model = AppModel()
    defer { model.shutdown() }
    try await waitFor("authenticated launch") { model.connected && model.demo && !model.isCodex }
    let id = model.conversationID
    model.speak = false
    guard model.sendText("Hello test") else { throw URLError(.cannotConnectToHost) }
    try await waitFor("text turn") { model.messages.count == 2 && model.state == "Idle" }
    let reply = model.messages[1].text
    model.disconnect()
    guard !model.sendText("unsubmitted") && !model.microphoneRequested else { throw URLError(.unknown) }
    await model.reconnect()
    try await waitFor("reconnect without replay") {
      model.connected && model.conversationID == id && model.messages.count == 2 && model.messages.last?.text == reply
    }
    await model.openConversation(nil)
    try await waitFor("new conversation") { model.connected && model.conversationID != id && model.messages.isEmpty }
    let empty = model.conversationID
    model.drafts[model.draftKey] = "unsent"
    model.disconnect()
    await model.reconnect()
    try await waitFor("recover empty chat draft") {
      model.connected && model.conversationID != empty && model.messages.isEmpty && model.drafts[model.draftKey] == "unsent"
    }
    await model.refresh()
    guard model.conversations.count == 1 else { throw URLError(.unknown) }
    await model.openConversation(id)
    try await waitFor("switch history without mixing drafts") {
      model.connected && model.messages.count == 2 && model.conversationID == id && model.drafts[model.draftKey] == nil
    }
    guard await model.saveMemory("test only", editing: nil), let key = model.memories.first?["id"] as? String,
          await model.saveMemory("updated", editing: key), await model.deleteMemory(key),
          model.memories.isEmpty else { throw URLError(.unknown) }
    print("PASS memory changes")
  }
}
