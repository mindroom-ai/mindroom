<div class="mr-hero" markdown>

<picture><source srcset="assets/logo-quarter-turn.avif" type="image/avif" media="(prefers-reduced-motion: no-preference)" /><img src="assets/logo.svg" alt="" width="128" height="128" /></picture>

# MindRoom

<p class="mr-support">
  Supported by
  <a href="https://allpurpose.com/">
    <img class="only-light" src="https://allpurpose.com/brand/wordmark-primary-green-xtrabold.svg" alt="All Purpose" width="144" height="20" referrerpolicy="no-referrer" />
    <img class="only-dark" src="https://allpurpose.com/brand/wordmark-light.svg" alt="All Purpose" width="144" height="20" referrerpolicy="no-referrer" />
  </a>
</p>

<p class="mr-tagline">AI agents that know you and your work, in a chat app anyone can use.</p>

<p class="mr-lede">
MindRoom gives you a personal AI agent for everything from family trips to your homelab, and gives teams shared agents connected to their email, chat, calendar, documents, tickets, and code.
They find what you need, write what you ask for, run recurring jobs on their own, and learn from every conversation, so they get better the more they are used.
It is open source, and you choose each agent's model: a local one that keeps your private life at home, or a frontier one for hard problems.
You can run all of it yourself: the chat app, the server, and the AI backend.
</p>

[:lucide-rocket: Get started](https://docs.mindroom.chat/getting-started/){ .md-button .md-button--primary }
[:lucide-play: See it in action](https://docs.mindroom.chat/showcase/){ .md-button }
[:lucide-arrow-right-left: Coming from OpenClaw?](https://docs.mindroom.chat/openclaw/){ .md-button }

</div>

<div class="mr-video">
<video controls playsinline preload="metadata" aria-label="Tour of MindRoom: approvals, a team thread, code, documents, and the browser" style="width: 100%" poster="https://github.com/user-attachments/assets/578109b5-9129-412b-b5ab-8bdb10da2e22" data-poster-light="https://github.com/user-attachments/assets/578109b5-9129-412b-b5ab-8bdb10da2e22" data-poster-dark="https://github.com/user-attachments/assets/e1ff7e10-bf9a-46a8-bf18-6f142130246a">
  <source src="https://github.com/user-attachments/assets/9c68a218-da26-47a5-a46f-7f0d4a2607fb" type="video/mp4" media="(prefers-color-scheme: dark)">
  <source src="https://github.com/user-attachments/assets/dfeece3b-ff67-4412-83fb-b02b6c531814" type="video/mp4">
</video>
</div>

## What People Use It For

=== "Personal"

    - Plan a family trip: flights, places to stay, a day-by-day itinerary, and a packing list.
    - Keep your calendar, reminders, and to-do lists in order, by voice from your phone.
    - Sort your personal email and draft replies, approving each one before it goes out.
    - Keep notes, a journal, and memories you can still find months later.
    - Track your budget, workouts, or anything else in files the agent keeps up to date.
    - Follow the topics you care about, with a digest that only arrives when there is something new.
    - Look after your homelab and smart home: check services, read logs, change configs, and control devices through Home Assistant, with approval for the actions you choose.
    - Build quick tools and scripts in the agent's own workspace.

=== "Work"

    - Find anything across email, chat, documents, tickets, and code, and see where each answer came from.
    - Get a morning briefing, or a summary of your week before every one-on-one.
    - Write status updates from what actually happened in chat and the tracker, not from what people remembered to report.
    - Turn a question into a report or an interactive presentation built from your own documents.
    - Triage the inbox, prepare for meetings, and draft emails, then approve each one before it is sent.
    - Investigate a technical question across specifications, code, and records, with every claim traced to its source.
    - Join a new team and ask its agent how the work fits together and whom to ask.

## Why MindRoom

<div class="grid cards mr-why" markdown>

-   ### :lucide-plug-zap:{ .lg } Agents that know you and your work

    ---

    Agents connect to 100+ tools, including Gmail, Google Drive, Slack, Jira, Confluence, GitHub, and any MCP server ([Tools](https://docs.mindroom.chat/tools/), [MCP Servers](https://docs.mindroom.chat/mcp/)), and search knowledge bases built from your folders and Git repositories ([Knowledge Bases](https://docs.mindroom.chat/knowledge/)).
    Each person can get a private room with their own agent ([Personal Rooms](https://docs.mindroom.chat/personal-rooms/)), each team can share agents that answer only its members ([Access Control](https://docs.mindroom.chat/authorization/)), and agents can work as a team or hand tasks to each other ([Teams](https://docs.mindroom.chat/configuration/teams/), [Agent Orchestration](https://docs.mindroom.chat/tools/agent-orchestration/)).

-   ### :lucide-lock:{ .lg } Private where it matters

    ---

    You choose the model for each agent.
    A private agent can run on a local model through Ollama or llama.cpp, so you can share your most personal data with it, while an agent that writes code uses a frontier model from Anthropic, OpenAI, or Google ([Models](https://docs.mindroom.chat/configuration/models/)).
    Pair a local model with local memory and your own server to run chat and memory processing locally ([Memory](https://docs.mindroom.chat/memory/), [Deployment](https://docs.mindroom.chat/deployment/)).
    Use [AI Policy & Trust Zones](https://docs.mindroom.chat/ai-policy/) to restrict which AI services MindRoom can call for each agent.
    Each agent keeps its own memory, tools, and access, so what you tell a private agent stays out of shared ones, and rooms can be end-to-end encrypted ([End-to-End Encryption](https://docs.mindroom.chat/matrix/#end-to-end-encryption)).

-   ### :lucide-brain:{ .lg } They remember, and keep improving

    ---

    Agents keep what is worth remembering from every conversation without being asked, and look it up again when it becomes relevant ([Memory](https://docs.mindroom.chat/memory/)).
    A shared agent gets better as more people use it: what it learns while helping one person helps the next.
    With skill learning on, an agent also turns work it repeats into reusable skills, following the self-improvement loop of Hermes Agent ([Automatic Skill Learning](https://docs.mindroom.chat/skills/#automatic-skill-learning)).
    With a knowledge graph on, it builds a map of the people, projects, and documents its conversations and tools reveal, with when each fact held and where it came from, and can explore its sources on a schedule to fill it in ([Knowledge Graph](https://docs.mindroom.chat/knowledge-graph/)).
    You can teach it directly too: tell it a preference or a correction, and it is remembered.

-   ### :lucide-calendar-clock:{ .lg } They work while you don't

    ---

    Schedule recurring jobs in plain language, such as a daily briefing or a weekly report, including silent checks that post only when something changed ([Scheduling](https://docs.mindroom.chat/scheduling/)).
    Send a voice message from your phone ([Voice Messages](https://docs.mindroom.chat/voice/)), or call an agent and talk while it hands longer tasks to background agents ([Voice Calls](https://docs.mindroom.chat/voice-calls/)).

-   ### :lucide-shield-check:{ .lg } Safe to give real access

    ---

    - Sending or changing something can wait for your one-tap approval, which shows exactly what will be sent and to whom ([Tool Approval](https://docs.mindroom.chat/tool-approval/)).
    - Code can run in isolated workers ([Workers & Sandboxing](https://docs.mindroom.chat/deployment/sandbox-proxy/)), and agents can be kept off the open internet except for sites a person approves ([Approved Egress](https://docs.mindroom.chat/deployment/approved-egress/)).
    - Each agent answers only the people and rooms you allow ([Access Control](https://docs.mindroom.chat/authorization/)).
    - It all runs on [Matrix](https://docs.mindroom.chat/matrix/), an open messaging standard, with optional end-to-end encryption, that governments chose for their own secure messaging: France's Tchap, the German armed forces' BwMessenger, Germany's national healthcare messenger TI-Messenger, and a messenger NATO is testing all run on it.

    The [Security Model](https://docs.mindroom.chat/architecture/security-posture/) documents exactly which boundary protects what.

-   ### :lucide-messages-square:{ .lg } A chat app built for agents

    ---

    MindRoom builds its own client, MindRoom Chat, on the [web](https://chat.mindroom.chat), on [iPhone and iPad](https://docs.mindroom.chat/ios/), on the [Mac](https://docs.mindroom.chat/installation/macos-app/), and on [Android](https://play.google.com/store/apps/details?id=com.mindroom_ai.app), along with the server and the AI backend.
    So agents are not limited to what Slack or WhatsApp can display:

    - Replies stream in with every tool call shown, and you can stop them at any time ([Streaming Responses](https://docs.mindroom.chat/streaming/)).
    - Approval cards and clickable questions sit right in the conversation ([Interactive Questions](https://docs.mindroom.chat/interactive/)).
    - An agent can work in its own browser that you watch live and take over, for example to log in ([Worker Computer](https://docs.mindroom.chat/tools/worker-computer/#watch-take-control-and-resume)).
    - An agent running on a server across the world can still use your laptop, or any computer you pair: the apps and folders you allow and the shell commands you approve, over end-to-end encrypted Matrix with no open ports ([Desktop Bridge](https://docs.mindroom.chat/tools/desktop/)).
    - An agent can open an interactive page next to the conversation, such as a dashboard, a presentation, or a form you answer in place ([Interactive Canvases](https://docs.mindroom.chat/canvases/)).
    - You can switch the model for a thread or a room from the chat ([Model Overrides in Chat](https://docs.mindroom.chat/configuration/models/#model-overrides-in-chat)).

-   ### :lucide-key-round:{ .lg } Yours to own

    ---

    - **Open source:** MindRoom is Apache 2.0 licensed, so you can run the whole stack on your own hardware, or use the [hosted Matrix server](https://docs.mindroom.chat/deployment/hosted-matrix/) and run only the backend yourself.
    - **Any model:** pick a model per agent, room, or thread, and switch the day a better one comes out ([Models](https://docs.mindroom.chat/configuration/models/)).
    - **Federated like email:** separate MindRoom deployments, such as groups with different data rules, can still share rooms where that is allowed.
    - **Extensible:** add your own tools, skills, and event hooks as plugins, which reload while MindRoom keeps running ([Plugins](https://docs.mindroom.chat/plugins/), [Hooks](https://docs.mindroom.chat/hooks/)).

-   ### :lucide-globe:{ .lg } Works where you already are

    ---

    Matrix bridges bring the same agents, with the same memory, to Slack, Telegram, WhatsApp, Discord, and email ([Bridges](https://docs.mindroom.chat/deployment/bridges/)).
    Agents also answer any OpenAI-compatible client ([OpenAI-Compatible API](https://docs.mindroom.chat/openai-api/)), and tools like Claude Code and Codex can use them through the [MCP Gateway](https://docs.mindroom.chat/deployment/mcp-gateway/).

</div>

## How MindRoom Compares

AI apps such as ChatGPT, Claude, and Gemini can connect to your email, calendar, and documents, but each one ties those connections to one company.
Connect your inbox to ChatGPT, and OpenAI's servers process it for OpenAI's models only; using Claude or Gemini as well means connecting everything again, handing your data to another company, and teaching it about you from scratch.
In MindRoom you connect once: your accounts, memory, and documents live in MindRoom, which can run on your own machine, and every agent uses them with the model that fits.
A cloud model sees only what its agent sends it, and an agent on a local model, with local memory and your own server, keeps everything at home.

Agents such as OpenClaw and Hermes Agent plug into existing messaging apps through one adapter per app.
That lets them reach many apps, but each app decides what the agent can show.
MindRoom takes the opposite approach.

| | Agents inside other messaging apps | MindRoom |
|---|---|---|
| Who they serve | Usually one person's assistant | Personal agents for everyone and shared agents for teams, in rooms where people and agents work together, with access control |
| What agents can show | Whatever each app allows, mostly text and simple buttons | Its own client: approval cards, live tool traces, voice calls, a browser you can take over, and interactive pages |
| How they connect | One adapter per messaging app | One open, encrypted protocol, plus bridges for reach |
| Where messages go | Through each messaging platform | On servers you can run yourself, where rooms can be end-to-end encrypted |

Coming from OpenClaw? MindRoom reads OpenClaw workspace files and skills; see [Import from OpenClaw](https://docs.mindroom.chat/openclaw/).

## Get Started

<div class="grid cards" markdown>

-   ### :lucide-download:{ .lg } 1. Install & First Run

    ---

    Run `uvx mindroom run` and pair it with your MindRoom Chat account.

    [:lucide-arrow-right: Install & First Run](https://docs.mindroom.chat/getting-started/)

-   ### :lucide-sliders-horizontal:{ .lg } 2. Configuration

    ---

    Define agents, models, and teams in `config.yaml` or the [Dashboard](https://docs.mindroom.chat/dashboard/); most changes apply without a restart.

    [:lucide-arrow-right: Configuration](https://docs.mindroom.chat/configuration/)

-   ### :lucide-server:{ .lg } 3. Deployment

    ---

    Run MindRoom with Docker or Kubernetes when you are ready to share it.

    [:lucide-arrow-right: Deployment](https://docs.mindroom.chat/deployment/)

</div>
