import AppKit
import ImageIO

@main enum Icon {
    static func render(_ n:Int, _ frame:EyeFrame) -> CGImage {
        let c = CGContext(data:nil,width:n,height:n,bitsPerComponent:8,bytesPerRow:0,
                          space:CGColorSpaceCreateDeviceRGB(),bitmapInfo:CGImageAlphaInfo.noneSkipLast.rawValue)!
        c.translateBy(x:0,y:CGFloat(n))
        c.scaleBy(x:1,y:-1)
        drawFace(c,CGSize(width:n,height:n),frame:frame)
        return c.makeImage()!
    }
    static func main() throws {
        let png = NSBitmapImageRep(cgImage:render(1024,EyeFrame())).representation(using:.png,properties:[:])!
        try png.write(to:URL(fileURLWithPath:"Snappy/Assets.xcassets/AppIcon.appiconset/AppIcon.png"))
        if let file = CommandLine.arguments.dropFirst().first {
            let url = URL(fileURLWithPath:file) as CFURL
            let gif = CGImageDestinationCreateWithURL(url,"com.compuserve.gif" as CFString,100,nil)!
            CGImageDestinationSetProperties(gif,[kCGImagePropertyGIFDictionary:[kCGImagePropertyGIFLoopCount:0]] as CFDictionary)
            for i in 0..<100 {
                let frame = render(256,EyeFrame(tick:i,dance:i>=80))
                CGImageDestinationAddImage(gif,frame,[kCGImagePropertyGIFDictionary:[kCGImagePropertyGIFDelayTime:0.1]] as CFDictionary)
            }
            precondition(CGImageDestinationFinalize(gif))
        }
    }
}
