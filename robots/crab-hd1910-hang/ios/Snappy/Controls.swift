import SwiftUI

struct HandoverPanel: View {
    @ObservedObject var robot: Remote
    let hand: HandState
    let compact: Bool
    @State private var facing = false
    @State private var walkSpeed = 0.5
    private var dropKey: String { hand.actions.contains("drop_return") ? "drop_return" : "drop" }
    private var automatic: Bool { dropKey == "drop_return" }
    private var allowed: Bool {
        (hand.in_hold == true || (hand.owner && robot.owns)) &&
            robot.ready && robot.drive == .neutral && robot.armInput == .still
    }

    var body: some View {
        VStack(spacing: compact ? 6 : 12) {
            if !hand.carrying {
                Spacer(minLength:0)
                Image(systemName: hand.phase == "gripped" ? "shippingbox.fill" : "hand.raised")
                    .font(.largeTitle).foregroundStyle(Color.coral)
                Text("Right claw").font(.title2.bold())
            }
            Text(hand.carrying ? "Clear the landing area before dropping." :
                    hand.actions.contains("grip") ? "Place the prop and keep fingers clear." :
                    hand.actions.contains("open") || hand.actions.contains("release_held") ? "Support the prop before opening." : hand.guide)
                .multilineTextAlignment(.center).font(.subheadline.weight(.medium))
                .lineLimit(3).minimumScaleFactor(0.82).padding(.horizontal,6)
            if hand.carrying {
                HStack(spacing:10) {
                    VStack {
                        Button {
                            walkSpeed = walkSpeed >= 1 ? 0.5 : walkSpeed + 0.25
                        } label: {
                            Label("Walk \(Int(walkSpeed*100))%",systemImage:"arrow.triangle.2.circlepath")
                                .fontWeight(.bold).frame(minHeight:44)
                        }.disabled(!allowed).accessibilityIdentifier("carrySpeed")
                            .accessibilityHint("Cycles through 50, 75 and 100 percent walking speed.")
                        Stick(arm:false,robot:robot,speed:walkSpeed,facing:facing)
                        HStack {
                            press("Side ←") { robot.steer(Drive(side:walkSpeed)) } end: { robot.release() }
                            press("Side →") { robot.steer(Drive(side:-walkSpeed)) } end: { robot.release() }
                        }
                    }
                    VStack {
                        Button {
                            facing.toggle()
                        } label: {
                            Label(facing ? "Arm · Facing" : "Arm · Snappy",systemImage:"arrow.left.arrow.right")
                                .fontWeight(.bold).foregroundStyle(Color.live).frame(minHeight:44)
                        }.disabled(!allowed).accessibilityIdentifier("armView")
                            .accessibilityHint("Switches between facing Snappy and standing behind it.")
                        Stick(arm:true,robot:robot,speed:walkSpeed,facing:facing)
                        HStack {
                            armKey("Extend",ArmInput(reach:1))
                            armKey("Retract",ArmInput(reach:-1))
                        }
                    }
                }.font(.subheadline).disabled(!robot.carrying)
                HStack {
                    action("center","Center arm")
                    armKey("↶ Rotate",ArmInput(rotate:1))
                    armKey("Rotate ↷",ArmInput(rotate:-1))
                }
                HStack {
                    action("present","Hand back")
                    if hand.actions.contains(dropKey) { action(dropKey,automatic ? "Drop & stand" : "Drop here") }
                }
            } else {
                if hand.actions.isEmpty {
                    if hand.phase == "held" {
                        Text("Waiting for fresh feedback and a level Hold.").font(.footnote)
                    } else {
                        ProgressView().frame(height:48)
                    }
                } else {
                    ForEach(hand.actions,id:\.self) { key in
                        action(key,["grip":"Close claw","lift":"Lift block","open":"Open claw",
                                    "clear":"Retract open claw","release_held":"Open claw in place","finish":"Return to stand"][key] ?? key)
                    }
                }
                Spacer(minLength:0)
            }
        }
        .frame(maxWidth:.infinity,maxHeight:.infinity)
        .environment(\.layoutDirection,.leftToRight)
        .onDisappear { robot.aim(.still); robot.release() }
    }

    private func action(_ key:String,_ title:String) -> some View {
        Button {
            robot.handover(key)
        } label: {
            Text(title).font(.subheadline.bold()).lineLimit(1).minimumScaleFactor(0.7)
                .frame(maxWidth:.infinity,minHeight:44)
                .background(Color.surface,in:RoundedRectangle(cornerRadius:14))
                .foregroundStyle(allowed && hand.actions.contains(key) ? Color.live : Color.muted)
        }.disabled(!allowed || !hand.actions.contains(key)).accessibilityIdentifier("grasp-"+key)
    }
    private func armKey(_ title:String,_ input:ArmInput) -> some View {
        press(title) { robot.aim(input.fromView(facing:facing)) } end: { robot.aim(.still) }.disabled(!robot.carrying)
    }
    private func press(_ title:String,start:@escaping ()->Void,end:@escaping ()->Void) -> some View {
        PressKey(title:title,start:start,end:end)
    }
}

private struct PressKey:View {
    let title:String
    let start:()->Void
    let end:()->Void
    @GestureState private var down = false
    var body:some View {
        Text(title).font(.subheadline.bold()).lineLimit(1).minimumScaleFactor(0.75)
            .frame(maxWidth:.infinity,minHeight:44)
            .background(down ? Color.coral : Color.surface,in:RoundedRectangle(cornerRadius:14))
            .contentShape(Rectangle())
            .gesture(DragGesture(minimumDistance:0).updating($down) { _,v,_ in v = true })
            .onChange(of:down) { _,v in if v { start() } else { end() } }
    }
}

private struct Stick: View {
    let arm:Bool
    @ObservedObject var robot:Remote
    let speed:Double
    let facing:Bool
    @GestureState private var down = false
    @State private var knob = CGSize.zero
    var body:some View {
        GeometryReader { geo in
            let size = min(geo.size.width,geo.size.height)
            let radius = size*0.32
            ZStack {
                Circle().fill(Color.surface)
                Circle().stroke(Color.muted.opacity(0.24)).scaleEffect(0.68)
                ForEach(0..<4) { i in
                    Image(systemName:"chevron.up").font(.caption.bold()).foregroundStyle(Color.muted)
                        .offset(y:-size*0.405).rotationEffect(.degrees(Double(i)*90))
                }
                Circle().fill((arm ? Color.live : Color.coral).gradient)
                    .frame(width:size*0.36,height:size*0.36).offset(knob)
            }.frame(width:size,height:size).contentShape(Circle())
            .position(x:geo.size.width/2,y:geo.size.height/2)
            .gesture(DragGesture(minimumDistance:0).updating($down) { _,v,_ in v = true }
                .onChanged { v in
                    guard robot.carrying && radius > 0 else { return }
                    let x = Double(v.translation.width/radius), y = Double(v.translation.height/radius)
                    let scale = radius/max(1,hypot(x,y))
                    knob = CGSize(width:x*scale,height:y*scale)
                    if arm { robot.aim(ArmInput.pad(x:x,y:y).fromView(facing:facing)) }
                    else { robot.steer(.pad(x:x,y:y,speed:speed)) }
                })
        }
        .frame(minHeight:82,maxHeight:206)
        .accessibilityLabel(arm ? "Move arm left, right, up or down" : "Walk and turn")
        .onChange(of:down) { _,v in if !v { reset() } }
        .onChange(of:robot.carrying) { _,v in if !v { knob = .zero } }
    }
    private func reset() {
        knob = .zero
        if arm { robot.aim(.still) } else { robot.release() }
    }
}

struct Controls: View {
    @ObservedObject var robot: Remote
    let size: CGFloat
    @GestureState private var contact = false
    @State private var origin: Int?
    @State private var knob = CGSize.zero

    var body: some View {
        let travel = size * 0.32
        HStack(spacing:8) {
            flank(1)
            ZStack {
                Circle().fill(Color.base)
                ForEach([0.66,0.96],id:\.self) { d in
                    Circle().stroke(Color.muted.opacity(0.18)).scaleEffect(d)
                }
                ForEach(0..<4) { i in
                    Image(systemName:"chevron.up").font(.caption.bold())
                        .offset(y:-size*0.39).rotationEffect(.degrees(Double(i)*90))
                }
                Circle().fill((robot.steering ? Color.coral : Color.muted).gradient)
                    .frame(width:size*0.36,height:size*0.36)
                    .overlay(Circle().stroke(.white.opacity(0.3),lineWidth:2))
                    .shadow(color:.black.opacity(0.4),radius:6,y:4)
                    .offset(knob)
            }
            .frame(width:size,height:size)
            .contentShape(Circle())
            .accessibilityLabel("Walk and turn")
            .gesture(DragGesture(minimumDistance:0).updating($contact) { _,v,_ in v = true }
                .onChanged { v in
                    guard robot.steering, origin == nil || origin == 0 else { return }
                    origin = 0
                    let x = v.translation.width, y = v.translation.height
                    let gain = travel / max(travel,hypot(x,y))
                    knob = CGSize(width:x*gain,height:y*gain)
                    robot.steer(.pad(x:Double(x/travel),y:Double(y/travel),speed:robot.speed))
                }.onEnded { _ in finish(0) })
            flank(-1)
        }
        .foregroundStyle(Color.muted)
        .padding(8)
        .background(Color.surface,in:RoundedRectangle(cornerRadius:28))
        .opacity(robot.steering ? 1 : 0.58)
        .allowsHitTesting(robot.steering)
        .onChange(of:contact) { _, active in if !active { finish(0) } }
        .onChange(of:robot.steering) { _, active in if !active { reset() } }
        .onDisappear { reset() }
        .environment(\.layoutDirection,.leftToRight)
    }

    private func flank(_ direction:Int) -> some View {
        SideKey(left:direction == 1, pressed:origin == direction) {
            guard robot.steering, origin == nil else { return }
            origin = direction
            robot.steer(Drive(side:Double(direction)*robot.speed))
        } end: { finish(direction) }
    }
    private func finish(_ key:Int) {
        if origin == key { reset() }
    }
    private func reset() {
        if origin != nil { robot.release() }
        origin = nil
        knob = .zero
    }
}

private struct SideKey: View {
    let left: Bool
    let pressed: Bool
    let start: () -> Void
    let end: () -> Void
    @GestureState private var down = false

    var body: some View {
        Image(systemName:left ? "chevron.left.2" : "chevron.right.2")
            .font(.title3.bold())
            .frame(minWidth:44,maxWidth:.infinity,maxHeight:.infinity)
            .background(pressed ? Color.coral : Color.base.opacity(0.6),in:Capsule())
            .contentShape(Rectangle())
            .accessibilityLabel(left ? "Sidestep left" : "Sidestep right")
            .gesture(DragGesture(minimumDistance:0).updating($down) { _,v,_ in v = true }
                .onChanged { _ in start() }.onEnded { _ in end() })
            .onChange(of:down) { _, active in if !active { end() } }
    }
}
