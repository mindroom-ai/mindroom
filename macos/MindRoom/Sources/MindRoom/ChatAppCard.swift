import SwiftUI

/// One click installs the chat app on this Mac and opens it.
struct ChatAppCard: View {
    @ObservedObject var chatApp = ChatAppStore.shared
    var computerAccessHandoff = false

    var title: String {
        computerAccessHandoff ? "Computer Access is now built into MindRoom Chat" : "MindRoom Chat"
    }

    var primaryAction: (title: String, perform: () -> Void)? {
        guard chatApp.progress == nil else { return nil }
        let title = chatApp.installedURL == nil ? "Install MindRoom Chat" : "Open MindRoom Chat"
        return (title, chatApp.openOrInstall)
    }

    var body: some View {
        AppSectionCard {
            HStack(alignment: .firstTextBaseline) {
                Text(title).font(.headline)
                Spacer()
                Text(chatApp.installedURL == nil ? "Not installed" : "Installed")
                    .font(.callout).foregroundStyle(.secondary)
            }
            Text(computerAccessHandoff
                 ? "In MindRoom Chat, choose Give Mac Access in your agent’s room."
                 : "The chat app for this Mac, with Computer Access, voice messages, and Quick Capture. It installs next to MindRoom and updates itself.")
                .foregroundStyle(.secondary)
            if let action = primaryAction {
                Button(action.title, action: action.perform)
            } else if let progress = chatApp.progress {
                HStack(spacing: 10) {
                    ProgressView().controlSize(.small)
                    Text(progress)
                }
                .accessibilityElement(children: .combine)
            }
            if let error = chatApp.error {
                Text(error).foregroundStyle(.red).textSelection(.enabled)
            }
        }
        .onAppear { chatApp.refresh() }
    }
}
