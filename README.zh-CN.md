<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong>
</p>

<p align="center">
  <img src="docs/screenshots/orbital-logo.png" alt="Orbital" width="80">
</p>

<h1 align="center">Orbital</h1>
<h3 align="center">上下文是你的，agent 是可替换的。</h3>
<p align="center"><strong>开源上下文管家 · Agent 工作台</strong><br>把散落在各个 Agent 里的上下文，治理成精炼、随时复用的个人资产。</p>

<p align="center">
  <a href="https://github.com/zqiren/Orbital/releases/latest/download/Orbital-Setup.exe"><img src="https://img.shields.io/badge/Windows-%E4%B8%8B%E8%BD%BD%E5%AE%89%E8%A3%85%E5%8C%85_.exe-0078D6?style=for-the-badge&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCI+PHBhdGggZmlsbD0iI2ZmZiIgZD0iTTMgNC42bDcuNi0xLjA1djcuMzVIM3ptOC41LTEuMkwyMSAyLjF2OC44aC05LjV6TTMgMTIuMWg3LjZ2Ny4zNUwzIDE4LjR6bTguNSAwSDIxdjguOGwtOS41LTEuM3oiLz48L3N2Zz4=" alt="下载 Windows 安装包 (.exe)"></a>
  &nbsp;&nbsp;
  <a href="https://github.com/zqiren/Orbital/releases/latest/download/Orbital-macOS.dmg"><img src="https://img.shields.io/badge/macOS-%E4%B8%8B%E8%BD%BD%E5%AE%89%E8%A3%85%E5%8C%85_.dmg-000000?style=for-the-badge&logo=apple&logoColor=white" alt="下载 macOS 安装包 (.dmg)"></a>
</p>

<p align="center">可视化你不断生长的上下文：每一个 token，都在 Orbital 里构成你的上下文资产</p>

<p align="center"><img src="docs/screenshots/zh/project-tree.png" alt="Orbital 项目页的树视图（浅色）：上方是 38.5 亿的 token 总量和每个 agent 的会话数，下面是一棵立在目标、现状、决策、经验四条根上的树，每个文件夹是一根树枝，每个文件是一片叶子，颜色代表写它的 agent" width="100%"></p>
<p align="center"><strong>每个 token 都没白花</strong><br>所有 token 都沉淀成了可复用的上下文资产</p>

<p align="center"><img src="docs/screenshots/zh/project-orbit.png" alt="同一个项目的轨道视图（深色）：一片星系，每个文件一个点，按 agent 上色，按文件夹聚成带名字的星团" width="100%"></p>
<p align="center"><strong>上下文再多，新会话只读最要紧的部分</strong><br>根据项目目标实时维护，无需重读项目，随时接手</p>

你在 agent 上花的每一个 token 都会留下上下文：一个决策、一条经验、一个文件。平时它们锁在各自的会话和云端记忆里，但 Orbital 把你的上下文还给你，帮你累积治理，变成独属于你的个人上下文资产。

## 治理好的上下文，任何 agent 都能随时接手

### 1. 用你已经有的 agent

Orbital 运行的是你电脑上已经装好、已经登录的 agent，用的是你已经在付费的订阅套餐：Claude Code、Codex、Cursor、Antigravity、Kimi Code、MiniMax Code、Pi 以及其他命令行 agent。你也可以提供apikey，让Orbital agent来帮你管理上下文，派发不同的agent。

<p align="center"><img src="docs/screenshots/zh/agent-picker.png" alt="对话里打开的 agent 选择器：列出 Orbital、Antigravity、Claude Code、Codex、Cursor、MiniMax Code、Pi 等，Claude Code 和 Codex 旁边写着剩余额度，MiniMax Code 标着已达上限" width="100%"></p>

### 2. 任何 agent 都能接手另一个 agent 的会话

额度用完了、出了新模型、另一个agent更擅长这类活？直接在同一个对话里切换agent，无缝接着做。

<p align="center"><img src="docs/screenshots/zh/agent-switch.gif" alt="同一个 Orbital 对话里，MiniMax Code 提示额度用完；用户打开 agent 选择器切到 Codex，说「接着做」，Codex 按项目里记下的决策写出发布说明" width="100%"></p>

### 3. 任何 agent 都能叫其他 agent 来帮忙

跟 Claude Code 说一句「让 Codex 审一下这个修改」，它自己把任务交过去，Codex 从同一份项目上下文开始，审完的结果回到同一个对话里。你不用再在几个窗口之间复制粘贴。

<p align="center"><img src="docs/screenshots/zh/agent-call.gif" alt="同一个 Orbital 对话里，用户只说一句话，让 Claude Code 写更新说明再让 Codex 审一遍；Claude Code 写完后对话里出现带 Codex 图标的卡片，审完的结果由 Claude Code 汇报" width="100%"></p>

### 4. 所有 agent 的经验和产出，都给任何 agent 复用

永远不重复造轮子，每一个 token 都积累成可复用资产。

每一轮工作结束，Orbital 把变化记进项目文件夹里的普通文件：目标、现状（`PROJECT_STATE.md`）、决策（`DECISIONS.md`）、经验（`LESSONS.md`），以及 agent 做出来的所有产出。过时的替换掉，旧的归档，记忆一直在长，但始终短到 agent 开工前能完整读一遍。这些都不用你整理。

<p align="center"><img src="docs/screenshots/zh/project-orbit-folder.png" alt="轨道视图里选中了一个文件夹：它的星保持点亮，下方升起这个文件夹的文件列表，每个文件标着写过它的 agent" width="100%"></p>

## 换 agent 不丢上下文，现在就可以

12 月初，Notion、OpenAI、Microsoft 和 Nvidia 联名发了一封 [Interoperable Context 公开信](https://interoperable-context.org/letter)，大意是：上下文是用户自己的，换一个 AI 工具不该从头再来，四家要一起为此定标准。

在你自己的电脑上，这件事 Orbital 已经在做了。信里没管的记忆和对话记录，也一样带得走：

| 你想带走的 | 在 Orbital 里 |
|---|---|
| 给 agent 的要求 | 写在项目的 `orbital/instructions/` 里，谁来干活都先看。根目录还有一份 `AGENTS.md`，不经过 Orbital 直接打开项目的 agent 也找得到 |
| 技能 | 项目里的，加上你电脑上 Claude Code、Codex 已经装好的，汇成一张清单，哪个 agent 都能用 |
| 项目的来龙去脉 | 现状、决策、踩过的坑、文件索引，四个文件，每轮干完活自动更新 |
| 做出来的东西 | 都在项目文件夹里，索引里一行一个路径 |
| 工具 | 连接器登录一次，你的 agent 都能用 |
| 记忆和对话记录（信里没管） | 每次对话原样留在 `orbital/sessions/`。聊到一半换 agent，新来的会拿到前情摘要，要细节自己去翻完整记录 |

照着公开信一条条对的版本在 [orbital.top/interoperable-context](https://orbital.top/interoperable-context/)。Orbital 是独立项目，和这个工作组没有关系。

## 三步开始

1. **下载，打开。** macOS（Apple Silicon，13 及以上，已签名并通过公证）或 Windows 10/11。
2. **Orbital 找到你的 agent**，把你和它们做过的项目导入进来。
3. **接着干活。** 用哪个 agent 都行，也可以在工作台发一句话，让 Orbital 挑项目和 agent。

<p align="center"><img src="docs/screenshots/zh/workbench.png" alt="工作台：一个输入框发出任何任务，下面是来自 Claude Code、MiniMax Code、Orbital 和 Codex 的卡片列表，分属两个项目，其中一张是带几个一键选项的提问" width="100%"></p>

同时支持：
1. 定时任务
2. 任务路由
3. Orbital本身也是一个agent，欢迎接入任何apikey

各项功能的用法见[使用教程](https://orbital.top/guide/)。架构、同类对比和开发说明见 [Under the hood](docs/UNDER-THE-HOOD.md)（英文）。

Windows 安装包暂未做代码签名，SmartScreen 会提示一次：点 **「更多信息」→「仍要运行」**。Agent 的命令在一个独立的低权限账户下运行，[说明见这里](docs/UNDER-THE-HOOD.md#the-agentos-worker-account-windows)（英文）。

<details>
<summary>从源码运行</summary>

```bash
git clone https://github.com/zqiren/Orbital.git && cd Orbital
pip install -e ".[desktop]"                 # Python 3.11+
cd web && npm install && cd ..              # Node.js 18+
python -m uvicorn agent_os.api.app:create_app --factory --port 8000
cd web && npx vite --host 127.0.0.1 --port 5173   # 另开一个终端
```

浏览器打开 `http://localhost:5173`。
</details>

## 社区

<p align="center">
  <img src="docs/screenshots/wechat-qr.png" alt="微信二维码：加作者微信，拉你进 Orbital 用户反馈群" width="150"><br>
  <em>微信扫码加我，拉你进用户反馈群</em>
</p>
<p align="center">
  <a href="https://discord.gg/57v7dku8JU"><img src="https://img.shields.io/badge/Discord-%E5%8A%A0%E5%85%A5%E7%A4%BE%E5%8C%BA-5865F2?style=for-the-badge&logo=discord&logoColor=white" alt="加入 Orbital Discord"></a>
</p>

## 赞助致谢

<p align="center">
  <a href="https://watcha.cn"><img src="docs/screenshots/watcha-logo.png" alt="观猹 (Watcha)" width="96"></a>
</p>

Orbital 由 **[观猹 (Watcha)](https://watcha.cn)** 赞助支持，观猹是 **[词元跳动 (TokenDance)](https://tokendance.space)** 背后的团队。中国大陆的新用户在引导页可以一键登录词元跳动，免费领取 Token，直接开始使用。

## 遥测（Telemetry）

每天一条匿名汇总：只有计数，不含提示词、文件和路径。在 **设置 → 数据与隐私** 里可以看到实际发送的内容，也可以一键关闭。字段说明见 [docs/TELEMETRY.md](docs/TELEMETRY.md)。

## License

[GPL-3.0](LICENSE)
