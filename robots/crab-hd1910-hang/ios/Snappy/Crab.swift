import CoreGraphics

// Coordinates in a 320 x 176 view, increasing down the screen.
func drawCrab(_ c: CGContext, _ size: CGSize, good: Set<Int>, bad: Set<Int>) {
    let k = min(size.width/320,size.height/176)
    c.translateBy(x:(size.width-320*k)/2,y:(size.height-176*k)/2)
    c.scaleBy(x:k,y:k)
    let ink = CGColor(red:0.065,green:0.085,blue:0.13,alpha:1)
    let red = CGColor(red:1,green:0.29,blue:0.23,alpha:1)
    let dark = CGColor(red:0.77,green:0.13,blue:0.16,alpha:1)
    let light = CGColor(red:1,green:0.56,blue:0.37,alpha:1)
    let mint = CGColor(red:0.32,green:0.95,blue:0.76,alpha:1)
    let white = CGColor(gray: 1, alpha: 1)
    func dot(_ x: CGFloat,_ y: CGFloat,_ r: CGFloat,_ color: CGColor) {
        c.setFillColor(color)
        c.fillEllipse(in:CGRect(x:x-r,y:y-r,width:r*2,height:r*2))
    }
    func pill(_ x:CGFloat,_ y:CGFloat,_ w:CGFloat,_ h:CGFloat,_ radius:CGFloat,_ color:CGColor) {
        c.setFillColor(color)
        c.addPath(CGPath(roundedRect:CGRect(x:x,y:y,width:w,height:h),cornerWidth:radius,cornerHeight:radius,transform:nil))
        c.fillPath()
    }
    for right in [false,true] {
        c.saveGState()
        if right { c.translateBy(x:320,y:0); c.scaleBy(x:-1,y:1) }
        let limbs: [[CGPoint]] = [
            [.init(x:104,y:81),.init(x:71,y:82),.init(x:48,y:67),.init(x:47,y:45),.init(x:48,y:24)],
            [.init(x:103,y:104),.init(x:55,y:101),.init(x:25,y:124)],
            [.init(x:115,y:126),.init(x:82,y:137),.init(x:68,y:161)]]
        for (i,points) in limbs.enumerated() {
            c.setLineCap(.round); c.setLineJoin(.round)
            c.setStrokeColor(i == 0 ? red : dark)
            c.setLineWidth(14); c.addLines(between:points); c.strokePath()
        }
        dot(47,37,29,red)
        c.setFillColor(ink)
        c.addLines(between:[.init(x:43,y:0),.init(x:59,y:39),.init(x:85,y:15)])
        c.fillPath()
        pill(124,33,14,42,7,dark)
        dot(131,36,16,red); dot(131,36,11,ink); dot(134,33,4,white)
        for (i,points) in limbs.enumerated() {
            for (j,p) in points.enumerated() {
                let id = (right ? 40 : 10) + i*10+j
                dot(p.x,p.y,7,ink)
                dot(p.x,p.y,4.4,bad.contains(id) ? CGColor(red:1,green:0.77,blue:0.06,alpha:1) : good.contains(id) ? mint : light)
            }
        }
        c.restoreGState()
    }
    pill(111,63,98,78,27,dark)
    pill(111,58,98,74,27,red)
    pill(126,68,68,5,2.5,light)
    pill(127,83,66,33,16,ink)
    for x:CGFloat in [144,168] { pill(x,91,8,16,4,white) }
}
