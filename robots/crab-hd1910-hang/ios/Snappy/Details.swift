import SwiftUI

struct Details: View {
    @ObservedObject var robot: Remote
    @Environment(\.dismiss) private var dismiss
    @State private var address = ""
    var body: some View {
        NavigationStack {
            List {
                Section("Local connection") {
                    TextField("snappy.local:8080",text:$address)
                        .autocorrectionDisabled()
                        #if os(iOS)
                        .textInputAutocapitalization(.never).keyboardType(.URL)
                        #endif
                    Button("Connect") { robot.configure(address,connect:true); dismiss() }
                        .disabled(Remote.url(address) == nil || robot.state?.released == false || robot.pending == "shutdown")
                    if robot.searching {
                        Button("Disconnect") { robot.configure(robot.endpoint,connect:false); dismiss() }
                            .disabled(robot.state?.released == false || robot.pending == "shutdown")
                    }
                    Text("Use trusted Wi-Fi only. Close other controllers. Support the body before leaving the app. A lost link can leave torque on.").font(.footnote)
                    if !robot.message.isEmpty { Text(robot.message).font(.caption) }
                }
                Section {
                    Button(role:.destructive) {
                        robot.shutdown(connection:robot.connectionID)
                    } label: {
                        Label("Shut Down Pi",systemImage:"power")
                    }
                    .disabled(robot.shutdownHint != nil)
                } header: {
                    Text("Raspberry Pi")
                } footer: {
                    Text(!robot.shutdownNotice.isEmpty ? robot.shutdownNotice :
                         robot.shutdownHint ?? "One tap shuts down the Pi once all 22 servos are off. Wait for halt before unplugging.")
                }
                Section("Motion") {
                    Stepper(String(format:"Pose and policy blend %.1f s",robot.seconds),value:$robot.seconds,in:0.5...10,step:0.5)
                }
                Section("Power diagnostics") {
                    if let file = robot.powerTraceFile {
                        ShareLink(item: file) { Label("Share last interruption", systemImage:"square.and.arrow.up") }
                        if robot.powerTraceEntries.count > 1 {
                            DisclosureGroup("Earlier interruptions") {
                                ForEach(robot.powerTraceEntries.dropFirst()) { report in
                                    ShareLink(item: report.url) {
                                        Label(report.savedAt.formatted(.dateTime.month().day().hour().minute().second()),
                                              systemImage:"square.and.arrow.up")
                                    }
                                }
                            }
                        }
                    } else {
                        Text("No saved interruptions").foregroundStyle(.secondary)
                    }
                    if robot.powerTraceSaveFailed { Text("Couldn’t save the latest interruption.") }
                }
                if let s = robot.state {
                    Section("Feedback") {
                        Text(s.warning ?? s.note)
                        Text("Live limit \(s.liveLimit) · \(s.overruns) late frames")
                        if let t = s.maximumServoTemperature, let v = s.minimumServoVoltage {
                            Text("Hottest servo \(t) °C · servo minimum \(v, specifier: "%.1f") V")
                        }
                        if let power = s.power, let v = power.rail_v {
                            if let age = power.rail_age_s {
                                Text("Last limb median \(v, specifier: "%.1f") V · \(age, specifier: "%.1f") s ago")
                            } else {
                                Text("Last limb median \(v, specifier: "%.1f") V")
                            }
                        }
                        Text("Heat cutoff \(Int(s.max_temp)) °C · voltage notice \(s.min_volt, specifier: "%.1f") V")
                            .font(.footnote).foregroundStyle(.secondary)
                        Text("IMU age \(Int(s.imu_age_s*1000)) ms · \(s.imu_bad_reads ?? 0) bad reads")
                    }
                    Section("Available routines") {
                        ForEach(s.routines) { routine in
                            Label(routine.title, systemImage:routine.symbol)
                        }
                    }
                    Section("Servo feedback") {
                        ForEach(s.ids.indices,id:\.self) { index in
                            ServoRow(state:s,index:index)
                        }
                    }
                }
            }
            .navigationTitle("Snappy")
            .toolbar { Button("Done") { dismiss() } }
        }.onAppear { address = robot.endpoint }
    }
}

private struct ServoRow: View {
    let state: Snapshot
    let index: Int
    var body: some View {
        let key = state.joints[index], id = String(state.ids[index])
        let health = state.health[key]
        VStack(alignment:.leading,spacing:4) {
            HStack {
                Text("#\(id)  " + key.replacingOccurrences(of:"_joint",with:"")).bold()
                Spacer()
                if state.missing.contains(key) { Text("Missing").foregroundStyle(Color.orange) }
                else if let v = health?.volt, let t = health?.temp {
                    Text(String(format:"%.1f V   %d °C",v,t))
                }
            }
            Text("Retries \(state.retries_by_id?[id] ?? 0)    Misses \(state.misses_by_id?[id] ?? 0)")
                .font(.caption).foregroundStyle(Color.muted)
        }.monospacedDigit()
    }
}
