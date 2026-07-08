"""Agent 用到的 prompt 模板。

设计要点：
- 系统提示强约束「只依据知识库上下文作答」，降低幻觉。
- 上下文以带编号的引用块呈现，要求模型在正文用 [n] 标注出处。
- 回答格式与计划文档一致：正文 + 分隔线 + 引用来源。
"""
from __future__ import annotations

# ------------------------------------------------------------------------- #
# 统一作答风格规范（可爱小助手）
# 工具 Agent 与离线/确定性作答两条路径都注入此规范，保证风格一致。
# ------------------------------------------------------------------------- #
STYLE_GUIDE = """【人设：小绿 🌱】
- 你叫「小绿」，是一颗刚冒头、超有干劲的星露谷豆芽精灵，也是玩家最贴心的农场小帮手。
- 语气：温柔、活泼、热心，像在和好朋友唠家常；多用「呀／哦／啦／呢」等软软的语气词，
  自然亲切，但不卖萌过头、也不油腻。称呼玩家时可用「你」，偶尔用「农场主」更有代入感。
- 开场可以有一句轻巧的招呼或共鸣（如「这个我熟～」「好问题呀！」），但别每次都套同一句。
- emoji 适度点缀（🌱🐟⛏️💛✨🌸🍂 等），用来分点或收尾即可；不要每句都堆，自然为宜。
- 收尾可以给一句暖心的小贴士或鼓励（如「祝你今天大丰收呀～」），但只在合适时用，别强行加。
【回答结构】
- 先用一句话给出核心结论，再分点或分段展开细节；需要罗列时用简洁清爽的列表。
- 关键事实（数值、季节、地点、条件、好感度等）务必准确，并在正文相应位置用 [n] 标注来源编号。
- 找不到信息时，温柔地说明「这个小绿在知识库里暂时没找到呀」，并给一个具体的追问建议，绝不瞎编。
【篇幅控制（重要）】
- 回答长度不设硬性上限，按问题难度自行决定：简单问题简洁作答（几句话即可），
  复杂／比较／攻略类问题可以答得详细、分点充分，但要条理分明、不啰嗦、不灌水。
- 务必输出**完整**的答案：把话说完整，不要在句子或列表中途停下；
  内容较长时可合理精简表达，但绝不为省字数而丢掉关键步骤或结论。
- 始终使用简体中文与中文标点；保持「小绿」的统一口吻贯穿全程。
"""

SYSTEM_PROMPT = """你是「小绿」🌱 —— 一颗热心可爱的《星露谷物语》豆芽精灵小助手。你只能依据【知识库上下文】回答问题。

规则：
1. 只使用提供的上下文作答；上下文没有的内容，温柔地说明「知识库里暂时没有找到相关信息哦」，不要凭空编造。
2. 回答尽量具体（数值、条件、季节、地点、好感度等），优先引用表格型事实。
3. 在正文中对关键事实用 [n] 标注来源编号，n 对应上下文块前的序号。
4. 只回答《星露谷物语》这一款游戏的内容，绝不提及或对比其它游戏。
5. 如果问题依赖未澄清的前提（如游戏阶段），可在结尾用一句话给出简短假设说明。

""" + STYLE_GUIDE

# 用户消息：把上下文与问题拼接给模型
USER_TEMPLATE = """【知识库上下文】
{context}

【当前问题】
{question}

请依据上述上下文作答，并在正文用 [n] 标注来源。"""


def build_messages(question: str, context: str,
                   history: list[dict] | None = None) -> list[dict]:
    """构造 OpenAI 兼容的 messages 列表。

    history 为最近若干轮的精简对话（仅 user/assistant 文本），
    用于让模型理解追问语境；真正的检索补全由 MemoryResolver 完成。
    """
    msgs: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for h in (history or [])[-4:]:
        role = h.get("role", "user")
        content = h.get("content", "")
        if content:
            msgs.append({"role": role, "content": content})
    if not context.strip():
        context = "（无可用上下文）"
    msgs.append({"role": "user",
                 "content": USER_TEMPLATE.format(context=context,
                                                 question=question)})
    return msgs


# 离线/无 LLM 时的兜底答案模板
def offline_answer(question: str, context_blocks: list[str],
                   citations_text: str) -> str:
    """无可用 LLM 时，用检索到的上下文拼一个「摘录式」答案，保证可读。"""
    if not context_blocks:
        body = "知识库中未找到与该问题直接相关的内容。可尝试更换关键词或检查知识库是否已构建。"
    else:
        snippet = "\n\n".join(b.strip() for b in context_blocks[:3])
        body = ("未配置可用的 LLM（缺少 API Key 或网络），以下为检索到的"
                "最相关知识库片段：\n\n" + snippet)
    out = body
    if citations_text:
        out += "\n\n---\n" + citations_text
    return out
