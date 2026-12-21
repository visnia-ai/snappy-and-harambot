import SwiftUI

@Observable final class RaceFraming {
    static let tips = [
        "Low wide · Harambot left, Snappy right", "Push in on Snappy’s face",
        "Low portrait · move closer", "Arc toward Snappy’s side",
        "Track the lead from the side", "Start high · leave a tile clear ahead",
        "Stay with Harambot in front", "Follow Snappy toward the box",
        "Push in as the empty claw reaches", "Leave the top third clear for the reel",
        "Hold close on the open claw", "Lock camera through the swap · follow after lift",
        "Side view · Harambot 50 cm ahead", "Keep both lanes and release in frame",
        "Low · Harambot’s feet and empty floor", "Track the retreat from the side",
        "Rise to show the pass", "Push in on Harambot’s reaction",
        "Track both from the side", "Move high · include the tape",
        "Straight down · lock on the stripe", "Follow Snappy low · Harambot behind"]
    static let all: [String:[[[[Int]]]]] = {
        guard let url = Bundle.main.url(forResource:"RaceGuides",withExtension:"json"),
              let data = try? Data(contentsOf:url) else { return [:] }
        return (try? JSONDecoder().decode([String:[[[[Int]]]]].self,from:data)) ?? [:]
    }()
    var kit: Int { insert ? shot-100 : (second ? 12 : 0) }
    var locked = false
    var enlarged = false
    var metres = 2
    var opening = 12.5
    var shot = 20
    var started: Date?
    var live = false
    var revealA = false
    var loading = false
    var hidden = false
    var insert: Bool { (100...121).contains(shot) }
    var second: Bool { shot == 22 || shot == 23 }
    var cut: Race.Cut { insert ? Race.Cut(shot:kit+1) : .master }
    var label: String { insert ? String(format:"%02d ",kit+1) + RaceReference.labels[kit] : (second ? "2 · Throw + finish" : "1 · Start + offer") }
    var tip: String {
        if insert { return Self.tips[kit] }
        if shot % 2 == 1 { return "High angle · keep both lanes in the square" }
        return second ? "Track from Snappy’s side · pan to the tape" : "Start facing both · arc to Snappy’s side"
    }
    func reset() { started = nil; live = false }
    func select(_ id:Int) {
        reset(); shot = id; hidden = false; enlarged = false
    }
    func guideTime(_ t:Double) -> Double {
        if insert {
            if loading && cut == .reveal { return 11.0 / 24.0 }
            if live && cut == .reveal {
                let split = 11.0 / 24.0
                return revealA ? split * min(1,max(0,t-2.4)/2.4) : split + (1-split)*min(1,max(0,t-2.6))
            }
            // Retiming applies to guides only. The saved movie stays at camera speed.
            let delay = [2.4,2.4,2.4,2.7,2.7,2.7,2.7,2.7,6.6,3.8,5.0,2.6,2.6,5.5,2.4,2.4,2.7,2.4,2.7,2.7,2.7,2.7][kit]
            let span = [2.7,1.6,2.6,3.0,4.0,4.0,4.0,2.5,3.0,3.5,2.5,1.0,2.5,2.4,2.1,2.1,3.0,2.9,4.0,4.0,3.6,1.6][kit]
            return live ? min(1,max(0,t-delay)/span) : t.truncatingRemainder(dividingBy:span+0.6)/span
        }
        if !second {
            if t < 2.4 { return t }
            if t < opening+2.4 { return 2.4+(t-2.4)*6/opening }
            return 8.4+t-opening-2.4
        }
        let sprint = metres == 2 ? 6.4 : 14.2
        if t < 8.6 { return t }
        if t < 13.2 { return t }
        if t < 8.6+sprint { return 13.2+(t-13.2)*12.7/(sprint-4.6) }
        return 25.9+t-8.6-sprint
    }
    func begin() { live = true; started = Date() }
}

struct RaceGuide: View {
    let guide: RaceFraming
    var body: some View {
        TimelineView(.animation(minimumInterval:0.08, paused:guide.started == nil)) { clock in
            let frames = RaceFraming.all[String(guide.shot)] ?? []
            let t = max(0,clock.date.timeIntervalSince(guide.started ?? clock.date))
            let index = Int(guide.guideTime(t) * (guide.insert ? Double(max(0,frames.count-1)) : 10))
            let n = guide.live || guide.insert ? min(frames.count-1,index) : index % max(1,frames.count)
            Canvas { context,size in
                guard frames.indices.contains(n), !guide.hidden else { return }
                let w = size.width
                let square = CGRect(x:0,y:(size.height-w)/2,width:w,height:w)
                context.stroke(Path(square),with:.color(.white.opacity(0.65)),style:StrokeStyle(lineWidth:1,dash:[5,5]))
                for (j,paths) in frames[n].enumerated() {
                    let color:Color = j == 0 ? .coral : .cyan
                    for vertices in paths {
                        var path = Path()
                        for k in stride(from:0,to:vertices.count-1,by:2) {
                            let point = CGPoint(x:CGFloat(vertices[k])*w/480,
                                y:size.height/2 + (CGFloat(vertices[k+1])-480)*w/480)
                            if k == 0 { path.move(to:point) } else { path.addLine(to:point) }
                        }
                        path.closeSubpath()
                        context.fill(path,with:.color(color.opacity(0.12)))
                        context.stroke(path,with:.color(.black.opacity(0.6)),lineWidth:3)
                        context.stroke(path,with:.color(color),lineWidth:1.6)
                    }
                }
            }
        }.allowsHitTesting(false)
    }
}

struct KitStill: View {
    let index: Int
    static let source = UIImage(named:"RaceBoard")?.cgImage
    var body: some View {
        if let source = Self.source, let tile = source.cropping(to:CGRect(
            x:72+564*(index%3),y:310+670*(index/3),width:528,height:528)) {
            Image(decorative:tile,scale:1).resizable().aspectRatio(contentMode:.fit)
        }
    }
}

struct RaceReference: View {
    let guide: RaceFraming
    var interactive: Bool
    @State private var spacing = false
    var body: some View {
        VStack {
            HStack(alignment:.top) {
                if !guide.hidden {
                    Button {
                        guide.enlarged.toggle()
                    } label: {
                        KitStill(index:guide.kit)
                            .frame(width:guide.enlarged ? 208 : 72)
                            .clipShape(RoundedRectangle(cornerRadius:8))
                            .overlay(RoundedRectangle(cornerRadius:8).stroke(.white.opacity(0.65)))
                    }
                }
                Spacer()
                if interactive {
                    VStack(alignment:.trailing) {
                        Menu("22 takes") {
                            ForEach(Self.labels.indices,id:\.self) { i in
                                Button(String(format:"%02d  ",i+1)+Self.labels[i]) {
                                    guide.select(100+i)
                                    guide.enlarged = false
                                }
                            }
                        }
                        Button("Finish gap") { spacing = true }
                    }.font(.caption.bold()).padding(10).background(.black.opacity(0.72),in:RoundedRectangle(cornerRadius:10))
                }
            }
            Spacer()
        }.padding(9)
        .sheet(isPresented:$spacing) {
            VStack {
                Image("RaceFinish").resizable().scaledToFit()
                Button("Done") { spacing = false }.padding()
            }
        }
    }
    static let labels = ["Grid","The crab","The monkey","Launch","In the lead","The box","Eyes forward",
        "Approach","Pickup","The draw","Banana!","The reveal","The lead","Look back","Bounce",
        "Distracted","Overtaken","Double take","The chase","Run in","Photo finish","Winner"]
}
