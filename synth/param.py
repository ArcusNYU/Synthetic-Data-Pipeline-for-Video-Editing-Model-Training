from typing import Optional
# cd synth

# ================================================
# STEP1: python demo.py --i 0 --stages gate

# 得到face_scale_norm median xxx
# 根据median的区间先把各参数设置到预估的值

# ================================================
# STEP2: bald keyframe 0 & 144生成
# python demo.py --i 0 --stages base
bald_keyframe_core_grow_px: int = 15
bald_keyframe_feather_px: int = 15
# median    core   feather
# <0.06       clip veto 拒绝此条clip的编辑任务 因为达到了VACE api编辑能力的边界
# 0.06~0.1   -5      5     instance30是一个脸非常小的例子 需要降为0 甚至是降为负数 instance31则需要使用-5使得实际的dilate size为10 feather=5在这里是非常好的选择 在instance29,30上测试稳定
# 0.1~0.3    15      15
# 0.3~0.5    20      20    instance11 >0.4测试下来 20与25没有区别
# >0.5       25      25    instance14 >0.5测试下来 20与25与30没有区别
# python tune_base.py --c xx,yy --f zz --i 0
# NOTE: 通过观察和比对 视频第一帧和bald keyframe0 / 视频的最后一帧和bald keyframe144:
# 对于median较小的情况 需要考虑减小参数使得降低头发周围的像素失真以及人脸五官的失真
# 但是底线是不能出现gt头发的泄露(在bald keyframe中又重新被贴回来了)
# 而对于median较大的情况 需要考虑增大参数 从而使得bald keyframe中不出现gt残留的头发泄露 但是这个参数越大 意味着失真就越多

# ================================================
# STEP3: bald video生成
gen_dilate_size: Optional[int] = 30
# 3.1: python demo.py --i 0 --stages bald --dry  NOTE 先通过dry指令查看当前的gen_dilate_size下 本地电脑做出的ctrl_bald是否出现了[明显的头发泄露]或者[五官被mask盖住] 从而进行调整

bald_video_core_grow_px: int = 15
bald_video_feather_px: int = 15
# 3.2 python demo.py --i 0 --stages bald 
# median    gen    core   feather
# <0.1       5      0       5      instance29测试下来 暂时选择gen=15 原因未知 只是看起来是最好的 像素过小 难以阐述ctrl_bald出现问题的原因 core/feather选择5/10/15没有看出来区别  instance30选择5~15都有问题 原因在于bald_raw
#                                  instance30只有在选择gen=0的时候 才解决外星人大头的问题 这是WAN-VACE的能力边界 但是从instance29来看 gen_dilate_size必须至少是5 不能直接为0
# 0.1~0.12   20     10      10
# 0.12~0.2   30     15      15     instance45在gen=20的时候 出现了泄露的问题  original: 29
# 0.2~0.3    30     20      20
# 0.3~0.4    33     25      25
# >0.4       35     30      30     instance11 >0.4测试下来 35的gen明显就是要比30好 35刚好触到了人物的眉毛   core/feather选择30/35都可 具有细微的区别 所以观察>0.5的样本来决定这个阶梯该怎么进行设置
# >0.5       35     30      30     instance14 >0.5 测试下来 35比41更加自然  core/feather使用30/35还没有看出来区别
# python tune_bald.py --c xx,yy --f zz --i 0
# NOTE: 肉眼观察: 选定bald.mp4中有明显问题的一帧 观察bald_raw.mp4(API生成)是否已经出现了问题 如果是 则查看ctrl_bald.mp4来分析
# 然后查看是否是keyframe0和keyframe144引起的问题 如果都不是 则意味着需要调整bald video blending的core&feather参数

# ================================================
# STEP4: edit keyframe生成
edited_keyframe_core_grow_px: int = 0
edited_keyframe_feather_px: int = 5
# python demo.py --i 0 --stages edit
# NOTE: 观察edited_keyframe.jpg是否出现了异常情况 如果有:
# python tune_edit.py --c xx,yy --f zz --i 0
# median    core   feather
# <0.1       -5       5
# 0.1~0.2    0        5           根据Instance25的结果产生 原因在于seedream api产生的结果出现了错位 所以尽可能压缩edited result的结果范围  instance13测出来使用0-5更连续 instance2测出来眉毛更加连续
# >=0.2      5        5

# ================================================
# STEP5: transfer video生成
transfer_face_shrink_px: int = 10
# python demo.py --i 0 --stages transfer --dry  NOTE 先通过dry指令查看当前的shrink下 产生的ctrl_transfer视频中 是否避免了gt头发的泄露 同时又尽可能地不影响人物的五官 甚至能保持耳朵的完整
# median    shrink   
# <0.1       0        instance29使用10时出现了 transfer_raw的问题   =5时缓解  使用0/5没有明显区别 使用5理论上更好 因为能够使得生成的头发发丝盖过bald VACE的生成问题 使用0的时候麦克风恢复
# 0.1~0.12   5
# 0.12~0.2   10       对于instance2 使用shrink=10没问题  instance=13只能用这个
# 0.2~0.3    15       对于instance1 使用shrink=10的时候出现了问题
# 0.3~0.4    20       对于0.3~0.4 其实20是一个居中的值 对于instance0 如果使用15会出现问题 所以就针对这个区间锁死为20
# >0.4       25       对于instance11 选用20的时候 已经触到了眉毛 根据instance17来看 需要尝试25
# >0.5       25       
# NOTE: 在>0.4时 提升shrink的好处在于 能够使得transfer video的生成区域更多 在blend back的时候说不定能够盖住bald video中产生的接缝线

transfer_video_core_grow_px: int = 0
transfer_video_feather_px: int = 5
# python demo.py --i 0 --stages transfer
# median    core   feather
# <0.1       -5      5
# 0.1~0.2    0       5          instance2选用0+5和选用5+10的时候没有看出来区别 有可能为了保守操作 后期对于<0.2还是采用5+10
# 0.2~0.3    5       10         instance1选用这个组合依然是一个中立的选择
# 0.3~0.4    5       10         instance0选用5的时候 波动得到缓解 同时尽可能使得transfer video在加入dilated mask之后 能够盖住周围的VACE模糊区域
# >0.4       10      15         选用10&15之后 闪烁减少 更加适配 shrink=25的选择
# >0.5       10      15         instance14中选用10+15更加稳定 从但是需要继续测试 因为这个具有数据特异性 选用15+20之后 头发经过干扰耳朵的区域相对更加稳定
# python tune_transfer.py --c xx,yy --f zz --i 0
# NOTE: 观察transfer.mp4是否出现了异常情况 常见的问题为背景部分出现了不匹配/突变/像素闪烁 以及人物的五官出现了失真 或者头发区域出现了颜色波动


