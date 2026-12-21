import SwiftUI
import AVKit

struct StairPanel: View {
    @ObservedObject var robot: Remote
    let film: () -> Void
    @State private var player: AVPlayer?
    @State private var full = false

    var body: some View {
        VStack(alignment:.leading,spacing:12) {
            Text("Stairs").font(.title2.bold())
            let phase = robot.state?.stair_stage
            let action = robot.stairAction
            let token = robot.state?.stair_token
            Text("Start in claws-down Hold facing the open 20 cm step. Keep hands clear and use independent fall support.")
            let title = ["finding":"Finding edge…","placed":"Climb one","climbing":"Climbing…","withdrawing":"Withdrawing…"][phase ?? ""] ?? "Find edge"
            Button {
                if let action { robot.advanceStairs(action,token:token) }
            } label: {
                Label(title, systemImage:phase == "placed" ? "stairs" : "scope")
                    .font(.headline).frame(maxWidth:.infinity,minHeight:52)
                    .foregroundStyle(action == nil ? Color.muted : Color.black)
                    .background(action == nil ? Color.surface : Color.coral,in:RoundedRectangle(cornerRadius:13))
            }.disabled(action == nil).accessibilityIdentifier("stairAdvance")
            Text(phase == nil ? "This Pi needs the new stair controller." :
                 phase == "ready" ? (action == nil ? "Requires control and a level, claws-down Hold." : "After placement, tap Climb one within 3 s or Snappy withdraws.") :
                 phase == "placed" ? "Check both claws. Snappy withdraws after 3 s." : robot.state?.note ?? "")
                .foregroundStyle(phase == nil ? Color.orange : Color.muted)
            Button(action:film) {
                Label("Film climb one",systemImage:"video.fill")
                    .frame(maxWidth:.infinity,minHeight:46)
            }.disabled(robot.stairActive).accessibilityIdentifier("filmStairs")
            Divider()
            Text("Simulation previews").font(.headline)
            HStack {
                preview("Find edge",false)
                preview("Climb two steps",true)
            }
            if let player {
                VideoPlayer(player:player).aspectRatio(1.6,contentMode:.fit)
            }
            Text("Two steps are shown in simulation. Climb one attempts only the first step. A missed pivot can cause a fall.").foregroundStyle(Color.muted)
        }.font(.subheadline).padding(.horizontal,6)
        .onDisappear { player?.pause() }
    }

    private func preview(_ label:String,_ climb:Bool) -> some View {
        Button {
            guard let url = Bundle.main.url(forResource:climb ? "StairClimb" : "StairReach",withExtension:"mp4") else { return }
            player?.pause()
            full = climb
            player = AVPlayer(url:url)
            player?.play()
        } label: {
            Label(label,systemImage:"play.circle").frame(maxWidth:.infinity,minHeight:44)
                .foregroundStyle(player != nil && full == climb ? Color.live : Color.coral)
        }
    }
}
