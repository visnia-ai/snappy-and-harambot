import AVFoundation
import UIKit
import WebKit

/// AI mode's voice: a WebRTC call from the iPhone straight to OpenAI, on the Mac owner's ChatGPT subscription. The Mac's
/// Codex negotiates it: the offer goes to the AI bridge, its answer comes back. WebKit holds the peer connection, the
/// microphone (with echo cancellation) and the playback, in a one-point web view kept in the window so it isn't
/// suspended. No audio passes through the Mac.
@MainActor
final class VoiceCall: NSObject, WKUIDelegate {
    private var web: WKWebView?
    private var onOffer: ((String) -> Void)?
    private var onFailure: ((String) -> Void)?

    func start(offer: @escaping (String) -> Void, failed: @escaping (String) -> Void) throws {
        guard let window = UIApplication.shared.connectedScenes
            .compactMap({ ($0 as? UIWindowScene)?.keyWindow }).first else { throw CocoaError(.featureUnsupported) }
        let audio = AVAudioSession.sharedInstance()
        try audio.setCategory(.playAndRecord, mode: .voiceChat, options: [.defaultToSpeaker])
        try audio.setActive(true)
        onOffer = offer
        onFailure = failed
        let configuration = WKWebViewConfiguration()
        configuration.allowsInlineMediaPlayback = true
        configuration.mediaTypesRequiringUserActionForPlayback = []
        configuration.userContentController.add(Relay(self), name: "call")
        let web = WKWebView(frame: CGRect(x: 0, y: 0, width: 1, height: 1), configuration: configuration)
        web.alpha = 0.01
        web.isUserInteractionEnabled = false
        web.accessibilityElementsHidden = true
        web.uiDelegate = self
        window.addSubview(web)
        // An https origin makes the page a secure context, which getUserMedia requires. Nothing is fetched from it.
        web.loadHTMLString(Self.page, baseURL: URL(string: "https://harambot.invalid/"))
        self.web = web
    }

    func accept(_ sdp: String) {
        guard let web, let literal = try? JSONSerialization.data(withJSONObject: sdp, options: .fragmentsAllowed) else {
            return
        }
        web.evaluateJavaScript("answer(\(String(decoding: literal, as: UTF8.self)))")
    }

    func stop() {
        guard let web else { return }
        web.evaluateJavaScript("hangup()")
        web.configuration.userContentController.removeScriptMessageHandler(forName: "call")
        web.removeFromSuperview()
        self.web = nil
        onOffer = nil
        onFailure = nil
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }

    fileprivate func received(_ body: Any) {
        guard let message = body as? [String: Any], let event = message["event"] as? String else { return }
        switch event {
        case "offer":
            if let sdp = message["sdp"] as? String { onOffer?(sdp) }
        case "state":
            if let state = message["value"] as? String, state == "failed" || state == "closed" {
                onFailure?("The voice call dropped.")
            }
        case "error":
            onFailure?("Voice call: \(message["message"] as? String ?? "failed").")
        default:
            break
        }
    }

    func webView(_ webView: WKWebView, requestMediaCapturePermissionFor origin: WKSecurityOrigin,
                 initiatedByFrame frame: WKFrameInfo, type: WKMediaCaptureType,
                 decisionHandler: @escaping (WKPermissionDecision) -> Void) {
        decisionHandler(type == .microphone ? .grant : .deny)
    }

    private static let page = """
    <!doctype html><meta charset="utf-8"><audio id="voice" autoplay playsinline></audio>
    <script>
    let pc, mic;
    const post = (message) => webkit.messageHandlers.call.postMessage(message);
    async function start() {
      try {
        pc = new RTCPeerConnection();
        pc.ontrack = (event) => {
          const voice = document.getElementById("voice");
          voice.srcObject = event.streams[0];
          voice.play().catch((error) => post({event: "error", message: "playback " + error.message}));
        };
        pc.onconnectionstatechange = () => post({event: "state", value: pc.connectionState});
        mic = await navigator.mediaDevices.getUserMedia({audio: {echoCancellation: true, noiseSuppression: true,
                                                                 autoGainControl: true}});
        for (const track of mic.getTracks()) pc.addTrack(track, mic);
        pc.createDataChannel("oai-events");
        await pc.setLocalDescription(await pc.createOffer());
        post({event: "offer", sdp: pc.localDescription.sdp});
      } catch (error) {
        post({event: "error", message: String(error && error.message || error)});
      }
    }
    async function answer(sdp) {
      try { await pc.setRemoteDescription({type: "answer", sdp}); }
      catch (error) { post({event: "error", message: "answer " + error.message}); }
    }
    function hangup() {
      try { if (mic) for (const track of mic.getTracks()) track.stop(); if (pc) pc.close(); } catch (error) {}
    }
    start();
    </script>
    """
}

/// WKUserContentController keeps its handlers: relay through a weak reference so the call can go away.
private final class Relay: NSObject, WKScriptMessageHandler {
    weak var call: VoiceCall?
    init(_ call: VoiceCall) { self.call = call }

    func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage) {
        let body = message.body
        MainActor.assumeIsolated { call?.received(body) }
    }
}
