import AVFoundation
import AppKit
import SwiftUI
import WebKit

struct ChatMessage: Identifiable {
  var id: String
  var role: String
  var text: String
  var interrupted = false
  var isTaskActivity = false
}
@MainActor final class AppModel: ObservableObject {
  @Published var backend = "local"
  @Published var backendBusy = false
  @Published var codexReadiness: [String: Any] = [:]
  @Published var codex = CodexPresentationState()
  @Published var codexTasks: [[String: Any]] = []
  @Published var codexVoices: [String] = []
  @Published var codexVoice = ""
  @Published var codexValidation = false
  @Published var codexShortcut = UserDefaults.standard.object(forKey: "ariCodexShortcut") as? Bool ?? true {
    didSet { UserDefaults.standard.set(codexShortcut, forKey: "ariCodexShortcut") }
  }
  var setAutomationActive: ((Bool) -> Void)?
  @Published var connected = false
  @Published var state = "Starting"
  @Published var notice = ""
  @Published var messages: [ChatMessage] = []
  @Published var transcript = ""
  @Published var profile = "everyday"
  @Published var availableProfiles = ["everyday", "quiet"]
  @Published var language = "auto"
  @Published var speechSettings = SpeechSettings()
  @Published var recognitionStatus = ""
  @Published var transcriptStatus = "draft"
  private var transcriptCaptureID = ""
  private var microphoneVersion = 1
  private var microphoneFrames = MicrophoneFraming()
  private var captureBegan: TimeInterval?
  private var releasedAt: TimeInterval?
  @Published var listening = false
  @Published var handsFree = false
  @Published var speak = true
  @Published var demo = false
  @Published var memoryGB = 0.0
  @Published var nativeMemoryGB = 0.0
  @Published var rendererMemoryGB = 0.0
  @Published var rendererMemoryAvailable = false
  @Published var swapGB = 0.0
  @Published var latency: Double?
  @Published var characterName = "Ari"
  @Published var characterID = "ari"
  @Published var visualMode = UserDefaults.standard.string(forKey: "ariVisualMode") ?? "illustration" {
    didSet {
      UserDefaults.standard.set(visualMode, forKey: "ariVisualMode")
      animate(overlayAppearanceEvent)
      syncAvatarCapabilities()
    }
  }
  @Published var overlayVisible = UserDefaults.standard.object(forKey: "ariOverlayVisible") as? Bool ?? true {
    didSet {
      UserDefaults.standard.set(overlayVisible, forKey: "ariOverlayVisible")
      setOverlayVisibility?(overlayVisible)
      syncAvatarCapabilities()
    }
  }
  let wardrobeCatalog: WardrobeCatalog
  @Published private(set) var overlayLook: OverlayLook
  @Published var randomizeOutfitOnStartup = OverlayLook.randomizesOnStartup(in: .standard) {
    didSet { UserDefaults.standard.set(randomizeOutfitOnStartup, forKey: OverlayLook.randomizeOnStartupKey) }
  }
  var setOverlayVisibility: ((Bool) -> Void)?
  @Published var characterFraming = UserDefaults.standard.string(forKey: "ariFraming") ?? "full" {
    didSet {
      UserDefaults.standard.set(characterFraming, forKey: "ariFraming")
      animate(["framing": characterFraming])
      resizeCharacter?()
    }
  }
  var resizeCharacter: (() -> Void)?
  var openCharacterStudio: (() -> Void)?
  @Published var persona = ""
  @Published var characters: [[String: Any]] = []
  @Published var memories: [[String: Any]] = []
  @Published var conversations: [[String: Any]] = []
  @Published var voices: [[String: Any]] = []
  @Published var voiceID = "character"
  @Published var voiceBusy = false
  @Published var inputLevel: Float = 0
  @Published var inputStatus = ""
  @Published private(set) var conversationID = ""
  private var historyID: String?
  @Published var drafts: [String: String] = [:]
  var draftKey: String {
    isCodex ? "codex/\(codex.hostID)/\(codex.threadID)" : "local/\(conversationID)"
  }
  let audio = AudioController()
  weak var webView: WKWebView?
  var showCharacter: (() -> Void)?
  private var process: Process?
  private var socket: URLSessionWebSocketTask?
  private var receiveTask: Task<Void, Never>?
  private var connectionID = UUID()
  private let sender = SpeechSender()
  @Published private(set) var microphoneRequested = false
  private var microphoneRequest = UUID()
  private var voicePreview: AVAudioPlayer?
  private var previewGeneration = UUID()
  private var releasePending = false
  private var warmAudio = Data()
  private var port = 0
  private let transport = LocalTransport.session()
  private let token = UUID().uuidString + UUID().uuidString
  private var pressureSource: DispatchSourceMemoryPressure?
  private var shuttingDown = false
  let root: URL
  init() {
    let catalog = WardrobeCatalog.load(from: Bundle.main.resourceURL?.appendingPathComponent("renderer/wardrobe-catalog.json"))
    wardrobeCatalog = catalog
    var random = SystemRandomNumberGenerator()
    overlayLook = OverlayLook.loadForStartup(defaults: .standard, catalog: catalog, using: &random)
    let configured =
      ProcessInfo.processInfo.environment["LVC_ROOT"]
      ?? ((try? String(
        contentsOf: Bundle.main.resourceURL!.appendingPathComponent("workspace.txt"),
        encoding: .utf8))?.trimmingCharacters(in: .whitespacesAndNewlines))
      ?? FileManager.default.currentDirectoryPath
    root = URL(fileURLWithPath: configured)
    audio.onPCM = { [weak self] data in
      guard let self else { return }
      if let began = self.captureBegan {
        self.captureBegan = nil
        self.state = "Recording"
        self.command(["type": "telemetry", "metric": "capture_startup", "seconds": ProcessInfo.processInfo.systemUptime - began])
      }
      if self.listening {
        self.sendData(data)
      } else if self.microphoneRequested {
        if self.warmAudio.count + data.count <= 320000 {
          self.warmAudio.append(data)
        } else {
          self.mute()
          self.notice = "Speech is still warming up. Please try Talk again."
        }
      }
    }
    sender.onFailure = { [weak self] in
      // Sending mute on the same failed socket would trigger another failure.
      self?.disconnect("Send failed. Reconnect in Settings and check history before retrying.")
    }
    audio.onPlaybackStarted = { [weak self] in
      guard let self else { return }
      self.command(["type": "telemetry", "metric": "playback_started", "seconds": 0])
      if let released = self.releasedAt {
        self.releasedAt = nil
        self.command(["type": "telemetry", "metric": "release_to_playback", "seconds": ProcessInfo.processInfo.systemUptime - released])
      }
    }
    audio.onPlaybackGap = { [weak self] seconds in
      self?.command(["type": "telemetry", "metric": "playback_gap", "seconds": seconds])
    }
    audio.onAck = { [weak self] turn, samples in
      self?.command(["type": "ack", "turn_id": turn, "samples": samples])
    }
    audio.onLevel = { [weak self] level in self?.animate(["level": level]) }
    audio.onInputLevel = { [weak self] level in self?.inputLevel = level }
    audio.onExpression = { [weak self] expression in self?.animate(["expression": expression]) }
    audio.onGesture = { [weak self] gesture in self?.animate(["gesture": gesture]) }
    audio.onFailure = { [weak self] message in
      if self?.isCodex == true { self?.endCodexVoice() } else { self?.mute() }
      self?.notice = message
    }
    pressureSource = DispatchSource.makeMemoryPressureSource(
      eventMask: [.normal, .warning, .critical], queue: .main)
    pressureSource?.setEventHandler { [weak self] in
      guard let self, let data = self.pressureSource?.data else { return }
      self.command([
        "type": "pressure",
        "pressure": data.contains(.critical)
          ? "critical" : data.contains(.warning) ? "warning" : "normal",
      ])
    }
    pressureSource?.resume()
    NSWorkspace.shared.notificationCenter.addObserver(
      forName: NSWorkspace.willSleepNotification, object: nil, queue: .main
    ) { [weak self] _ in Task { @MainActor in if self?.isCodex == true { self?.endCodexVoice() } else { self?.mute() } } }
    NSWorkspace.shared.notificationCenter.addObserver(
      forName: NSWorkspace.didWakeNotification, object: nil, queue: .main
    ) { [weak self] _ in
      Task { @MainActor in self?.notice = "Welcome back. The microphone is off." }
    }
    Task { await launch() }
  }
  func launch() async {
    guard process == nil else { return }
    let executable = root.appendingPathComponent(".venv/bin/python")
    guard FileManager.default.isExecutableFile(atPath: executable.path) else {
      state = "Setup needed"
      notice = "Run scripts/setup.sh in the project, then reopen the app."
      return
    }
    let p = Process()
    let pipe = Pipe()
    p.executableURL = executable
    p.arguments = [
      "-m", "companion", "--token-stdin", "--parent", String(ProcessInfo.processInfo.processIdentifier),
    ]
    if ProcessInfo.processInfo.arguments.contains("--demo") { p.arguments?.append("--demo") }
    let launchArguments = ProcessInfo.processInfo.arguments
    if let index = launchArguments.firstIndex(of: "--codex-validation-thread"), index + 1 < launchArguments.count {
      p.arguments?.append(contentsOf: ["--codex-validation-thread", launchArguments[index + 1]])
    }
    p.environment = LocalTransport.environment(from: ProcessInfo.processInfo.environment, root: root)
    let credentials = Pipe()
    p.standardInput = credentials
    p.currentDirectoryURL = root
    p.standardOutput = pipe
    let logs = root.appendingPathComponent(".runtime/app.log")
    FileManager.default.createFile(
      atPath: logs.path, contents: nil, attributes: [.posixPermissions: 0o600])
    p.standardError = try? FileHandle(forWritingTo: logs)
    p.terminationHandler = { [weak self] _ in
      Task { @MainActor in
        guard let self, !self.shuttingDown else { return }
        self.disconnect("The local service stopped. Reopen the app to restart it.")
      }
    }
    do {
      try credentials.fileHandleForWriting.write(contentsOf: Data((token + "\n").utf8))
      try credentials.fileHandleForWriting.close()
      try p.run()
      process = p
      let data = try await Task.detached {
        var line = Data()
        while line.count < 8192, let byte = try pipe.fileHandleForReading.read(upToCount: 1),
          !byte.isEmpty
        {
          if byte[0] == 10 { break }
          line.append(byte)
        }
        return line
      }.value
      guard let first = String(data: data, encoding: .utf8)?.split(separator: "\n").first,
        let bytes = String(first).data(using: .utf8),
        let info = try JSONSerialization.jsonObject(with: bytes) as? [String: Any],
        let found = info["port"] as? Int
      else { throw URLError(.cannotConnectToHost) }
      port = found
      for _ in 0..<60 {
        if (try? await request("health")) != nil { break }
        try await Task.sleep(for: .milliseconds(100))
      }
      await loadBackend()
      await connect()
      await refresh()
    } catch {
      notice = "Unable to start the local service: \(error.localizedDescription)"
      state = "Setup needed"
    }
  }
  func request(_ path: String, method: String = "GET", body: Any? = nil) async throws -> Any {
    var req = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/\(path)")!)
    req.httpMethod = method
    req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
    if let body {
      req.httpBody = try JSONSerialization.data(withJSONObject: body)
      req.setValue("application/json", forHTTPHeaderField: "Content-Type")
    }
    let (data, response) = try await transport.data(for: req)
    guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
      let detail =
        (try? JSONSerialization.jsonObject(with: data) as? [String: Any])?["detail"] as? String
      throw NSError(
        domain: "Companion", code: 1,
        userInfo: [NSLocalizedDescriptionKey: detail ?? "The local service rejected the request."])
    }
    return try JSONSerialization.jsonObject(with: data)
  }
  func disconnect(_ message: String? = nil) {
    connectionID = UUID()
    connected = false
    receiveTask?.cancel()
    receiveTask = nil
    sender.reset()
    socket?.cancel(with: .normalClosure, reason: nil)
    socket = nil
    audio.stopCapture()
    audio.stopPlayback()
    voicePreview?.stop()
    previewGeneration = UUID()
    setAutomationActive?(false)
    microphoneRequested = false
    microphoneRequest = UUID()
    warmAudio.removeAll()
    listening = false
    handsFree = false
    releasePending = false
    captureBegan = nil
    releasedAt = nil
    inputLevel = 0
    transcript = ""
    transcriptStatus = "draft"
    recognitionStatus = ""
    codex.apply(["type": "codex_disconnected"])
    state = "Disconnected"
    if let message { notice = message }
  }
  func reconnect() async {
    notice = ""
    await connect(conversation: isCodex ? nil : historyID, restoringEmptyChat: !isCodex && historyID == nil)
  }
  func connect(conversation: String? = nil, restoringEmptyChat: Bool = false) async {
    disconnect()
    let attempt = connectionID
    state = "Connecting"
    historyID = conversation
    if !restoringEmptyChat { conversationID = conversation ?? "" }
    messages = []
    if isCodex {
      codex = CodexPresentationState()
      codexTasks = []
    }
    // Wait for actual cleanup instead of assuming process teardown fits a fixed delay.
    var idle = false
    for _ in 0..<80 {
      let health = try? await request("health") as? [String: Any]
      guard attempt == connectionID, !Task.isCancelled else { return }
      if health?["session_active"] as? Bool == false { idle = true; break }
      try? await Task.sleep(for: .milliseconds(100))
    }
    guard attempt == connectionID, !Task.isCancelled else { return }
    guard idle else {
      disconnect("The local service isn’t ready. Try reconnecting in Settings.")
      return
    }
    var components = URLComponents(string: "ws://127.0.0.1:\(port)/" + (isCodex ? "codex/session" : "session"))!
    if let conversation, !isCodex {
      do {
        let rows = try await request("conversations/\(conversation)") as? [[String: Any]] ?? []
        guard attempt == connectionID, !Task.isCancelled else { return }
        messages = rows.map {
          ChatMessage(
            id: $0["id"] as? String ?? UUID().uuidString, role: $0["role"] as? String ?? "user",
            text: $0["generated"] as? String ?? "",
            interrupted: ($0["status"] as? String) == "interrupted")
        }
      } catch {
        if attempt == connectionID { disconnect("Couldn’t load the conversation. Try again in History.") }
        return
      }
      components.queryItems = [URLQueryItem(name: "conversation", value: conversation)]
    }
    var req = URLRequest(url: components.url!)
    req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
    let ws = transport.webSocketTask(with: req)
    socket = ws
    ws.resume()
    receiveTask = Task { [weak self] in
      do {
        while !Task.isCancelled {
          let msg = try await ws.receive()
          guard let self, self.socket === ws, !Task.isCancelled else { return }
          switch msg {
          case .data(let data): try self.audio.accept(data)
          case .string(let text):
            if let data = text.data(using: .utf8),
              let event = try JSONSerialization.jsonObject(with: data) as? [String: Any]
            {
              await self.handle(event, restoringEmptyChat: restoringEmptyChat)
            }
          @unknown default: break
          }
        }
      } catch {
        guard !Task.isCancelled, self?.socket === ws else { return }
        self?.disconnect("Connection lost. Reconnect in Settings. Nothing will be resubmitted automatically.")
      }
    }
  }
  func command(_ value: [String: Any]) {
    guard let data = try? JSONSerialization.data(withJSONObject: value),
      let text = String(data: data, encoding: .utf8)
    else { return }
    guard let ws = socket else { return }
    let kind = value["type"] as? String ?? ""
    let action = (value["codex"] as? [String: Any])?["action"] as? String
    let stopTask = kind == "stop" || action == "stop_task"
    sender.send(.string(text), socket: ws, urgent: kind == "mute" || stopTask || action == "voice_end", stopTask: stopTask)
  }
  private func sendData(_ data: Data) {
    guard let ws = socket else { return }
    sender.send(.data(microphoneVersion == 2 ? microphoneFrames.packet(data) : data), socket: ws)
  }
  func saveSpeechSettings() {
    command(["type": "speech_settings", "speech_settings": speechSettings.dictionary])
  }
  func recoverTranscription(_ action: String, text: String = "") {
    command(["type": "transcription_action", "transcription_action": action,
             "capture_id": transcriptCaptureID, "text": text])
  }
  func handle(_ event: [String: Any], restoringEmptyChat: Bool = false) async {
    if isCodex && handleCodex(event) { return }
    let type = event["type"] as? String ?? ""
    let turn = event["turn_id"] as? String ?? ""
    switch type {
    case "ready":
      connected = true
      state = "Ready"
      profile = event["profile"] as? String ?? "everyday"
      availableProfiles = event["available_profiles"] as? [String] ?? ["everyday", "quiet"]
      if let reason = event["profile_notice"] as? String, !reason.isEmpty { notice = reason }
      language = event["language"] as? String ?? "auto"
      microphoneVersion = (event["microphone_versions"] as? [Int])?.contains(2) == true ? 2 : 1
      if let settings = event["speech_settings"], let data = try? JSONSerialization.data(withJSONObject: settings),
         let decoded = try? JSONDecoder().decode(SpeechSettings.self, from: data) { speechSettings = decoded }
      if !isCodex && speechSettings.warm_up { command(["type": "prepare"]) }
      let oldKey = draftKey
      conversationID = event["conversation_id"] as? String ?? ""
      // The service prunes an empty chat on disconnect and allocates a fresh ID.
      if restoringEmptyChat, !isCodex, oldKey != draftKey, let draft = drafts.removeValue(forKey: oldKey) {
        drafts[draftKey] = draft
      }
      demo = event["demo"] as? Bool ?? false
      characterID = event["character_id"] as? String ?? "ari"
      syncAvatarCapabilities()
      await loadCharacter()
    case "state":
      state = (event["state"] as? String ?? "idle").capitalized
      animate(["state": (event["state"] as? String ?? "idle")])
    case "notice", "error":
      notice = event["message"] as? String ?? "Unknown error"
      if notice.hasPrefix("No speech was recognized") {
        if audio.capturedFrames == 0 {
          notice =
            "The microphone did not deliver audio. Check System Settings → Sound → Input, then try Talk again."
        } else if audio.capturedPeak < 0.005 {
          notice =
            "The microphone delivered silence. Check the input volume and selected device in System Settings → Sound → Input."
        }
      }
      if type == "error" {
        recognitionStatus = ""
        state = "Needs attention"
        microphoneRequested = false
        audio.stopCapture()
        listening = false
        handsFree = false
        microphoneRequest = UUID()
        warmAudio.removeAll()
      }
    case "listening":
      if let capture = event["capture_id"] as? String, capture.lowercased() != microphoneRequest.uuidString.lowercased() { return }
      listening = event["enabled"] as? Bool ?? false
      if listening {
        guard microphoneRequested else {
          mute()
          return
        }
        do {
          if !releasePending { try audio.startCapture(voiceProcessing: handsFree) }
          inputStatus = audio.captureFormat
          for start in stride(from: 0, to: warmAudio.count, by: 2048) {
            sendData(warmAudio.subdata(in: start..<min(start + 2048, warmAudio.count)))
          }
          warmAudio.removeAll(keepingCapacity: true)
          if releasePending { endPTT() }
        } catch {
          mute()
          notice = error.localizedDescription
        }
      } else {
        audio.stopCapture()
        microphoneRequested = false
        handsFree = false
        inputLevel = 0
      }
    case "preparation":
      recognitionStatus = (event["ready"] as? Bool == true || event["cancelled"] as? Bool == true) ? "" : "Preparing " + (event["worker"] as? String ?? "recognition").replacingOccurrences(of: "_", with: " ")
    case "speech_settings":
      if let settings = event["settings"], let data = try? JSONSerialization.data(withJSONObject: settings),
         let decoded = try? JSONDecoder().decode(SpeechSettings.self, from: data) { speechSettings = decoded }
      notice = "Speech preferences saved."
    case "transcript":
      if let capture = event["capture_id"] as? String, !capture.isEmpty {
        guard capture.lowercased() == microphoneRequest.uuidString.lowercased() else { return }
        transcriptCaptureID = capture
      }
      transcript = event["text"] as? String ?? ""
      transcriptStatus = event["status"] as? String ?? "draft"
      if transcriptStatus == "finalizing" { state = "Checking transcription" }
    case "turn":
      if !isCodex { historyID = conversationID }
      transcript = ""
      transcriptStatus = "final"
      audio.beginTurn(turn)
      messages.append(
        ChatMessage(id: UUID().uuidString, role: "user", text: event["user_text"] as? String ?? ""))
      messages.append(ChatMessage(id: turn, role: "assistant", text: ""))
    case "text":
      if let i = messages.firstIndex(where: { $0.id == turn }) {
        messages[i].text += event["text"] as? String ?? ""
      }
    case "cancel":
      audio.stopPlayback()
      if let i = messages.firstIndex(where: { $0.id == turn }) { messages[i].interrupted = true }
    case "done": latency = event["first_audio_seconds"] as? Double
    case "gesture":
      audio.applyGesture(
        turn: turn, gesture: event["gesture"] as? String ?? "",
        waitForAudio: event["wait_for_audio"] as? Bool ?? false)
    case "expression":
      audio.queueExpression(
        turn: turn, offset: (event["sample_offset"] as? NSNumber)?.uint64Value ?? 0,
        expression: event["expression"] as? String ?? "neutral")
    case "metrics":
      memoryGB = (event["process_rss_bytes"] as? Double ?? 0) / 1_000_000_000
      nativeMemoryGB = (event["native_rss_bytes"] as? Double ?? 0) / 1_000_000_000
      rendererMemoryGB = (event["renderer_rss_bytes"] as? Double ?? 0) / 1_000_000_000
      rendererMemoryAvailable = event["renderer_memory_available"] as? Bool ?? false
      swapGB = (event["system_swap_bytes"] as? Double ?? 0) / 1_000_000_000
    case "profile": profile = event["profile"] as? String ?? profile
    case "character":
      characterID = event["character_id"] as? String ?? "ari"
      await loadCharacter()
    default: break
    }
  }
  @discardableResult
  func sendText(_ text: String) -> Bool {
    guard canSend, socket != nil, !text.isEmpty else { return false }
    guard LocalTransport.fitsMessage(text) else {
      notice = "This message is too long. Shorten it or send it in parts."
      return false
    }
    if !isCodex && (microphoneRequested || listening) { mute() }
    notice = ""
    syncAvatarCapabilities()
    command(["type": "text", "text": text, "speak": speak])
    return connected
  }
  func syncAvatarCapabilities() {
    guard connected else { return }
    command([
      "type": "avatar", "avatar_mode": visualMode == "model" ? "model" : "illustration",
      "avatar_visible": overlayVisible,
      "reduced_motion": NSWorkspace.shared.accessibilityDisplayShouldReduceMotion,
    ])
  }
  func beginPTT() {
    if isCodex { if codexShortcut { toggleCodexVoice() }; return }
    guard connected, !microphoneRequested, !listening else { return }
    handsFree = false
    releasePending = false
    startMic(mode: "ptt")
  }
  func toggleTalk() {
    if isCodex { toggleCodexVoice(); return }
    if microphoneRequested && !handsFree {
      endPTT()
    } else {
      if microphoneRequested || listening { mute() }
      beginPTT()
    }
  }
  func endPTT() {
    if isCodex { return }
    guard microphoneRequested, !handsFree else { return }
    guard listening else {
      releasePending = true
      audio.finishCapture()
      releasedAt = ProcessInfo.processInfo.systemUptime
      return
    }
    audio.finishCapture()
    listening = false
    state = "Checking transcription"
    if releasedAt == nil { releasedAt = ProcessInfo.processInfo.systemUptime }
    command(["type": "commit", "capture_id": microphoneRequest.uuidString])
    command(["type": "telemetry", "metric": "capture_ended", "seconds": 0])
    microphoneRequested = false
    releasePending = false
  }
  func startMic(mode: String) {
    voicePreview?.stop()
    previewGeneration = UUID()
    if !isCodex { audio.stopPlayback() }
    microphoneRequested = true
    let request = UUID()
    microphoneRequest = request
    microphoneFrames = MicrophoneFraming(capture: request)
    captureBegan = ProcessInfo.processInfo.systemUptime
    releasedAt = nil
    transcript = ""
    transcriptStatus = "draft"
    warmAudio.removeAll(keepingCapacity: true)
    notice = ""
    state = "Starting microphone"
    let authorization = AVCaptureDevice.authorizationStatus(for: .audio)
    if authorization == .notDetermined {
      state = "Waiting for microphone permission"
      inputStatus = "Allow microphone access in the macOS permission dialog."
      NSApp.activate(ignoringOtherApps: true)
      Task {
        let granted = await AVCaptureDevice.requestAccess(for: .audio)
        openMicrophone(mode: mode, request: request, granted: granted)
      }
    } else {
      openMicrophone(mode: mode, request: request, granted: authorization == .authorized)
    }
  }
  private func openMicrophone(mode: String, request: UUID, granted: Bool) {
    guard microphoneRequested, microphoneRequest == request else { return }
    guard granted else {
      microphoneRequested = false
      handsFree = false
      notice = "Microphone access is off. Enable it in System Settings → Privacy & Security → Microphone."
      state = "Ready"
      return
    }
    if releasePending && warmAudio.isEmpty {
      microphoneRequested = false
      releasePending = false
      state = "Ready"
      notice = "Microphone access is ready. Click Talk, speak, then click Send voice."
      return
    }
    do {
      state = isCodex ? "Connecting voice" : "Starting microphone"
      // Local ASR accepts buffered startup audio. Codex uses a paced, one-second
      // RTP input queue: recording during negotiation then flushing warmAudio
      // overwhelms that queue. Open Codex capture only on the matching listening
      // event, after both the host and media connection acknowledge readiness.
      if !releasePending && !isCodex { try audio.startCapture(voiceProcessing: mode == "handsfree") }
      inputStatus = isCodex ? "Connecting voice; microphone is off until ready." : audio.captureFormat
      syncAvatarCapabilities()
      command(["type": "start", "mode": mode, "capture_id": request.uuidString,
               "microphone_version": microphoneVersion, "speak": isCodex || speak])
    } catch {
      mute()
      notice = error.localizedDescription
    }
  }
  func toggleHandsFree() {
    if listening || microphoneRequested {
      mute()
    } else {
      handsFree = true
      releasePending = false
      startMic(mode: "handsfree")
    }
  }
  func mute() {
    microphoneRequest = UUID()
    microphoneRequested = false
    releasePending = false
    listening = false
    handsFree = false
    inputLevel = 0
    state = "Ready"
    warmAudio.removeAll()
    audio.stopCapture()
    if !isCodex { stop() }
    command(["type": "mute"])
  }
  func stop() {
    let began = ProcessInfo.processInfo.systemUptime
    if microphoneRequested || listening {
      microphoneRequested = false; listening = false; handsFree = false
      microphoneRequest = UUID(); warmAudio.removeAll(); audio.stopCapture()
      command(["type": "mute"])
    }
    transcriptStatus = "draft"; transcript = ""; releasedAt = nil
    previewGeneration = UUID()
    voicePreview?.stop()
    audio.stopPlayback()
    command(["type": "stop"])
    // Measures completion of the local player stop, excluding device buffering.
    command(["type": "telemetry", "metric": "stop_cutoff", "seconds": ProcessInfo.processInfo.systemUptime - began])
  }
  func animate(_ data: [String: Any]) {
    guard let raw = try? JSONSerialization.data(withJSONObject: data),
      let json = String(data: raw, encoding: .utf8)
    else { return }
    webView?.evaluateJavaScript(
      "window.companion && window.companion(\(json))", completionHandler: nil)
  }
  var overlayAppearanceEvent: [String: Any] {
    var event = overlayLook.bridge
    event["visualMode"] = visualMode
    event["framing"] = characterFraming
    return event
  }
  func selectOverlayLook(_ keyPath: WritableKeyPath<OverlayLook, String>, _ value: String) {
    var next = overlayLook
    next[keyPath: keyPath] = value
    overlayLook = next.normalized(in: wardrobeCatalog)
    if let data = try? JSONEncoder().encode(overlayLook) {
      UserDefaults.standard.set(data, forKey: OverlayLook.savedLookKey)
    }
    // Send the new look and 3D mode together, without briefly loading the old look.
    visualMode = "model"
  }
  func refresh() async {
    do {
      memories = try await request("memories") as? [[String: Any]] ?? []
      conversations = try await request("conversations") as? [[String: Any]] ?? []
      characters = try await request("characters") as? [[String: Any]] ?? []
    } catch { notice = error.localizedDescription }
  }
  func loadCharacter() async {
    guard port > 0, connected else { return }
    let attempt = connectionID
    let id = characterID
    do {
      guard var c = try await request("characters/\(id)") as? [String: Any],
        attempt == connectionID, id == characterID else { return }
      characterName = c["name"] as? String ?? "Ari"
      persona = c["persona"] as? String ?? ""
      await loadVoices()
      guard attempt == connectionID, id == characterID else { return }
      var assets: [String: String] = [:]
      for layer in c["layers"] as? [[String: Any]] ?? [] {
        guard let name = layer["image"] as? String, assets[name] == nil else { continue }
        var components = URLComponents(string: "http://127.0.0.1:\(port)")!
        components.path = "/characters/\(id)/assets/\(name)"
        var req = URLRequest(url: components.url!)
        req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        let (data, response) = try await transport.data(for: req)
        guard attempt == connectionID, id == characterID else { return }
        guard (response as? HTTPURLResponse)?.statusCode == 200 else { continue }
        assets[name] = "data:image/png;base64," + data.base64EncodedString()
      }
      c["assets"] = assets
      var appearance = overlayAppearanceEvent
      appearance["character"] = c
      appearance["reducedMotion"] = NSWorkspace.shared.accessibilityDisplayShouldReduceMotion
      appearance["visible"] = overlayVisible && webView?.window?.occlusionState.contains(.visible) == true
      animate(appearance)
    } catch { notice = error.localizedDescription }
  }
  func loadVoices() async {
    let character = characterID
    do {
      let result = try await request("characters/\(character)/voices") as? [String: Any]
      guard character == characterID else { return }
      voices = result?["options"] as? [[String: Any]] ?? []
      voiceID = result?["selected"] as? String ?? "character"
    } catch { notice = error.localizedDescription }
  }
  func selectVoice(_ id: String) async {
    guard !voiceBusy else { return }
    voiceBusy = true
    defer { voiceBusy = false }
    let character = characterID
    stop()
    do {
      _ = try await request(
        "characters/\(character)/voice", method: "PUT", body: ["voice_id": id])
      if character == characterID { voiceID = id }
    } catch { notice = error.localizedDescription }
  }
  func previewVoice() async {
    mute()
    let generation = UUID()
    previewGeneration = generation
    let path = "characters/\(characterID)/voices/\(voiceID)/audio"
    do {
      var req = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/\(path)")!)
      req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
      let (data, response) = try await transport.data(for: req)
      guard previewGeneration == generation, !microphoneRequested else { return }
      guard (response as? HTTPURLResponse)?.statusCode == 200 else {
        throw NSError(
          domain: "Voice", code: 1,
          userInfo: [NSLocalizedDescriptionKey: "This voice preview is unavailable."])
      }
      voicePreview = try AVAudioPlayer(data: data)
      voicePreview?.play()
    } catch { notice = error.localizedDescription }
  }
  func savePersona() async {
    do {
      _ = try await request(
        "characters/\(characterID)/persona", method: "PUT",
        body: ["name": characterName, "persona": persona])
      await refresh()
      notice = "Character updated."
    } catch { notice = error.localizedDescription }
  }
  func createCharacter(name: String, persona: String, palette: String, useVoice: Bool) async -> Bool
  {
    do {
      let value =
        try await request(
          "characters", method: "POST",
          body: [
            "name": name, "persona": persona, "palette": palette, "use_ari_voice": useVoice,
          ]) as? [String: Any]
      if let identifier = value?["id"] as? String {
        command(["type": "character", "character_id": identifier])
        await refresh()
        return true
      }
    } catch { notice = error.localizedDescription }
    return false
  }
  func saveMemory(_ text: String, editing id: String?) async -> Bool {
    do {
      let path = id.map { "memories/\($0)" } ?? "memories"
      _ = try await request(path, method: id == nil ? "POST" : "PUT", body: ["text": text, "approved": true])
      await refresh()
      return true
    } catch { notice = error.localizedDescription; return false }
  }
  func deleteMemory(_ id: String) async -> Bool {
    do {
      _ = try await request("memories/\(id)", method: "DELETE")
      await refresh()
      return true
    } catch { notice = error.localizedDescription; return false }
  }
  func openConversation(_ id: String?) async {
    guard !codexValidation, !backendBusy else { return }
    if isCodex {
      await chooseBackend("local", conversation: id)
      return
    }
    await connect(conversation: id)
  }
  func deleteConversation(_ id: String) async {
    do {
      _ = try await request("conversations/\(id)", method: "DELETE")
      drafts.removeValue(forKey: "local/" + id)
      await refresh()
    } catch { notice = error.localizedDescription }
  }
  func exportHistory(diagnostics: Bool = false) {
    let panel = NSSavePanel()
    panel.nameFieldStringValue = diagnostics ? "speech-diagnostics.json" : "companion-history.json"
    panel.allowedContentTypes = [.json]
    guard panel.runModal() == .OK, let url = panel.url else { return }
    Task {
      do {
        let object = try await request(diagnostics ? (isCodex ? "codex/diagnostics" : "speech-diagnostics") : "export")
        try JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys])
          .write(to: url, options: .atomic)
      } catch { notice = error.localizedDescription }
    }
  }
  func importCharacter() {
    let panel = NSOpenPanel()
    panel.allowedContentTypes = [.zip]
    panel.allowsMultipleSelection = false
    guard panel.runModal() == .OK, let url = panel.url else { return }
    Task {
      do {
        let data = try Data(contentsOf: url)
        guard data.count <= 64 * 1024 * 1024 else {
          throw NSError(
            domain: "Import", code: 1,
            userInfo: [NSLocalizedDescriptionKey: "Character archive exceeds 64 MiB."])
        }
        let boundary = UUID().uuidString
        var body = Data(
          "--\(boundary)\r\nContent-Disposition: form-data; name=\"file\"; filename=\"character.zip\"\r\nContent-Type: application/zip\r\n\r\n"
            .utf8)
        body.append(data)
        body.append(Data("\r\n--\(boundary)--\r\n".utf8))
        var req = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/characters/import")!)
        req.httpMethod = "POST"
        req.httpBody = body
        req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        req.setValue(
          "multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
        let (result, response) = try await transport.data(for: req)
        let object = try JSONSerialization.jsonObject(with: result) as? [String: Any]
        guard (response as? HTTPURLResponse)?.statusCode == 200, let id = object?["id"] as? String
        else {
          throw NSError(
            domain: "Import", code: 1,
            userInfo: [
              NSLocalizedDescriptionKey: object?["detail"] as? String
                ?? "Invalid character archive."
            ])
        }
        command(["type": "character", "character_id": id])
        await refresh()
      } catch { notice = error.localizedDescription }
    }
  }
  func shutdown() {
    shuttingDown = true
    disconnect()
    audio.close()
    transport.invalidateAndCancel()
    pressureSource?.cancel()
    process?.terminate()
  }
}
