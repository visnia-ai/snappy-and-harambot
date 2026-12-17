// Render the pairing secret locally, in the terminal, or with --modules as JSON rows of "0"/"1" for Robot Studio's
// panel (ai_bridge.py --studio-info, which caches them beside the secret in ~/.config/harambot-ai, mode 600).
import CoreImage
import CoreImage.CIFilterBuiltins
import Foundation

guard let code = readLine(), Data(base64Encoded: code)?.count == 64 else {
    exit(1)
}
let filter = CIFilter.qrCodeGenerator()
filter.message = Data(code.utf8)
guard let image = filter.outputImage else { exit(1) }
let n = Int(image.extent.width)
var pixels = [UInt8](repeating: 0, count: n * n)
CIContext().render(image, toBitmap: &pixels, rowBytes: n, bounds: image.extent,
                   format: .L8, colorSpace: CGColorSpaceCreateDeviceGray())
guard pixels.contains(where: { $0 > 127 }) else {
    print("Paste this private code into Harambot.\n\(code)")
    exit(0)
}
func black(_ x: Int, _ y: Int) -> Bool {
    (0..<n).contains(x) && (0..<n).contains(y) && pixels[y * n + x] < 128
}
if CommandLine.arguments.contains("--modules") {
    let rows = (0..<n).map { y in String((0..<n).map { black($0, y) ? "1" : "0" }) }
    print(String(decoding: try! JSONSerialization.data(withJSONObject: rows), as: UTF8.self))
    exit(0)
}
print(CommandLine.arguments.last == "ai"
      ? "On your iPhone, tap AI and scan this private Mac code."
      : "On your iPhone, tap Pair Harambot and scan this private code.")
for y in stride(from: -4, to: n + 4, by: 2) {
    var row = ""
    for x in -4..<(n + 4) {
        row += [" ", "▀", "▄", "█"][(black(x, y) ? 1 : 0) + (black(x, y + 1) ? 2 : 0)]
    }
    print("\u{1B}[30;107m\(row)\u{1B}[0m")
}
print("Or paste this code into the app. Keep it private.\n\(code)")
