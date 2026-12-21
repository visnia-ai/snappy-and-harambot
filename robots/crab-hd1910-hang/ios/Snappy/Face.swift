import SwiftUI

// Share the same hand-drawn visor and neutral pixel frame with the app icon.
func drawFace(_ c: CGContext, _ size: CGSize, frame: EyeFrame = EyeFrame(), panel: Bool = false) {
    c.saveGState()
    defer { c.restoreGState() }
    if panel {
        let scale = min(size.width/1024,size.height/620)
        c.translateBy(x:size.width/2,y:size.height/2)
        c.scaleBy(x:scale,y:scale)
        c.translateBy(x:-512,y:-512)
    } else {
        c.scaleBy(x:size.width/1024,y:size.height/1024)
    }
    let ink = CGColor(red:0.07,green:0.08,blue:0.10,alpha:1)
    let cyan = CGColor(red:0.30,green:0.90,blue:1,alpha:1)
    c.setFillColor(CGColor(red:0.96,green:0.19,blue:0.14,alpha:1))
    if !panel { c.fill(CGRect(x:0,y:0,width:1024,height:1024)) }
    c.setFillColor(ink)
    c.move(to:CGPoint(x:512,y:243))
    c.addCurve(to:CGPoint(x:100,y:379),control1:CGPoint(x:220,y:243),control2:CGPoint(x:129,y:264))
    c.addCurve(to:CGPoint(x:162,y:716),control1:CGPoint(x:59,y:530),control2:CGPoint(x:80,y:668))
    c.addCurve(to:CGPoint(x:862,y:716),control1:CGPoint(x:296,y:795),control2:CGPoint(x:728,y:795))
    c.addCurve(to:CGPoint(x:924,y:379),control1:CGPoint(x:944,y:668),control2:CGPoint(x:965,y:530))
    c.addCurve(to:CGPoint(x:512,y:243),control1:CGPoint(x:895,y:264),control2:CGPoint(x:804,y:243))
    if panel {
        c.setStrokeColor(CGColor(red:0.96,green:0.19,blue:0.14,alpha:1))
        c.setLineWidth(46)
        c.drawPath(using:.fillStroke)
    } else { c.fillPath() }
    c.setFillColor(cyan)
    for side:CGFloat in [-1,1] {
        let x = 512 + side*208 + CGFloat(frame.look)*24
        let rows = frame.rows
        for (i,row) in rows.enumerated() {
            for (j,pixel) in row.enumerated() where pixel == "#" {
                c.fill(CGRect(x:x + CGFloat(j*24-72), y:512 + CGFloat(i*24-rows.count*12),
                              width:24.5,height:24.5))
            }
        }
    }
}

struct EyeFrame {
    var tick = 0
    var direction = 0
    var dance = false
    var warning = false

    var look: Int {
        if warning || dance { return 0 }
        if direction != 0 { return direction }
        switch tick % 80 {
        case 31,41: return -1
        case 32...40: return -2
        case 47,55: return 1
        case 48...54: return 2
        default: return 0
        }
    }
    var rows: [String] {
        if warning { return ["######","######"] }
        if dance && tick % 8 < 5 {
            return ["..##..",".####.","##..##","##..##"]
        }
        switch tick % 80 {
        case 19,67: return ["######"]
        case 18,20,66,68: return [".####.",".####.",".####."]
        default: return ["..##.."] + Array(repeating:".####.",count:8) + ["..##.."]
        }
    }
}

struct PixelFace: View {
    @Environment(\.accessibilityReduceMotion) private var reduced
    var panel = false
    var direction = 0
    var dance = false
    var warning = false
    var body: some View {
        TimelineView(.animation(minimumInterval:0.1,paused:reduced || warning)) { t in
            let tick = reduced ? 0 : Int(t.date.timeIntervalSinceReferenceDate*10)
            let frame = EyeFrame(tick:tick,direction:direction,dance:dance,warning:warning)
            Canvas { context,size in
                context.withCGContext { drawFace($0,size,frame:frame,panel:panel) }
            }
        }.accessibilityHidden(true)
    }
}
