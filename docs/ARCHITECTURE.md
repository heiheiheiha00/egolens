# 从一次提问读懂 EgoLens

从项目根目录的 [README](../README.md) 启动预览或工作台。下列路径相对于 [src/egolens](../src/egolens/)。

## 一次问答经过哪些模块

| 步骤 | 源码入口 | 输入与输出 |
| --- | --- | --- |
| 准备索引 | [ingest.py](../src/egolens/ingest.py) | 读取视频时长，逐段调用视觉服务，将描述和原片偏移写入索引 |
| 准备语音 | [audio/transcribe.py](../src/egolens/audio/transcribe.py) | 检测语音并转写，每句保留时间范围 |
| 接收问题 | [web/app.py](../src/egolens/web/app.py)、[runtime.py](../src/egolens/runtime.py) | 接收视频、问题和可选的目标标记，连接模型、索引及记忆库 |
| 确定对象与时间 | [core/conversational_rag.py](../src/egolens/core/conversational_rag.py)、[core/conversation_state.py](../src/egolens/core/conversation_state.py) | 结合本轮问题和已知对象，确定查询时间、对象及其指代 |
| 选择录像 | [core/hybrid_retrieval.py](../src/egolens/core/hybrid_retrieval.py) | 结合语义向量、关键词和可选转写筛选候选片段，排除提问时间之后的内容 |
| 读取画面 | [vision/selected.py](../src/egolens/vision/selected.py)、[services/tracker.py](../src/egolens/services/tracker.py) | 用户标记目标后，沿轨迹提取标框全景与近景，交给视觉模型 |
| 判断是否补看 | [core/feedback_rag.py](../src/egolens/core/feedback_rag.py) | 检查回答所缺信息，按子问题请求新的观察，保留窗口和引用编号 |
| 记住与更正 | [core/episodic_memory.py](../src/egolens/core/episodic_memory.py) | 按会话写入问题、观察与属性值。用新证据更正指定属性，后续提问按对象取回有效记录 |

## 需要区分的几个标识

- `clip_id` 标识索引中的一个片段。`media_offset` 是这个片段相对视频文件开头的秒数。将片段内的 `window` 加上该偏移，才是回放位置。
- `entity_ref.id` 标识会话中讨论的物体。一次跟踪的区域坐标会变化，同一个对象仍能在下一轮继续使用。
- `evidence_id` 供当前回答引用。`stable_id` 供记忆库关联原始观察。重新读取历史时，系统会检查原文件大小、修改时间与查询范围。
- `claim_id` 关联某项属性及其证据。屏幕状态被纠正时，同一台电脑的位置仍可继续使用。即使两条观察来自同一时间窗，也应分别保留它们支持的有效事实。

## 如何检查一个回答

先确认所选视频及时间范围，再用证据编号回放对应窗口。若画面正确但目标发生偏移，可在工作台补点并重新确认轨迹。若追问仍引用旧值，可检查更正所指的属性、来源编号和记录状态。对应的独立测试见 [test_memory.py](../tests/test_memory.py) 和 [test_retrieval.py](../tests/test_retrieval.py)。

模型权重和设备由 [环境配置](ENVIRONMENTS.md) 管理，视频索引格式见 [数据说明](DATA.md)。
