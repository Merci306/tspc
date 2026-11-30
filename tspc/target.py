"""硬件描述:编译器和模拟器共用的唯一参数来源。

做设计空间探索(DSE)时只改这里,例如 Target().with_(install_rows_per_cycle=16),
重新编译 + 重新模拟即可。标 [论文] 的取自 Groq 公开资料(ISCA'20/'22、RealScale 文档),
标 [假设] 的是没有公开数据、需要按你自己的设计填写的值。

单芯片一维版图(从西到东, 位置下标):
    0: MXM_W (plane 0..P-1)   1: SXM_W(置换 / 转置)+ C2C 西侧端口(偶数号链路)
    2 .. n+1:   MEM_W{n-1} .. MEM_W0      (W0 紧挨 VXM)
    n+2:        VXM
    n+3 .. 2n+2: MEM_E0 .. MEM_E{n-1}
    2n+3: SXM_E + C2C 东侧端口(奇数号链路)   2n+4: MXM_E (plane P..2P-1)
stream 上的数据每拍移动一个位置;东向 dir=+1,西向 dir=-1。

多芯片拓扑(简化的 Groq 风格):
    每 8 片一个 node,node 内全互联:芯片本地号 i 的链路 l (0..6) 连到本地号 (i+l+1)%8 的链路 6-l
    node 之间串成一条链:本地号 7 的链路 7 连到下一个 node 本地号 0 的链路 8
"""
import math
from dataclasses import dataclass, replace

EAST, WEST = +1, -1


@dataclass(frozen=True)
class Target:
    freq_ghz: float = 0.9            # [论文] GroqChip1 约 900 MHz
    vl: int = 320                    # [论文] 向量长度 320 B
    mem_slices_per_side: int = 44    # [论文] 东西各 44 个 MEM slice
    mem_words: int = 8192            # [论文] 每 slice 8192 个地址 x 320 B ≈ 2.6 MB
    streams_per_dir: int = 32        # [论文] 每个方向 32 条 stream
    mxm_planes_per_side: int = 2     # [论文] 共 4 个 MXM plane,东西各 2
    install_rows_per_cycle: int = 8  # [假设] 每 plane 每拍装几行权重(装满 320 行 = 40 拍)
    shadow_depth: int = 1            # [假设] 每个 plane 的影子权重缓冲个数(1 = 双缓冲:activate 之前只能预装 1 个 tile)
    vxm_alus: int = 16               # [论文] VXM 每拍最多 16 条向量指令
    mem_reads_per_cycle: int = 1     # [假设] 每个 slice 每拍 1 读
    mem_writes_per_cycle: int = 1    # [假设] 每个 slice 每拍 1 写
    lat_mem_read: int = 3            # [假设] SRAM 读出 -> 上 stream
    lat_vxm: int = 4                 # [假设] VXM 运算延迟
    lat_mxm: int = 24                # [假设] MXM 输入向量 -> 输出结果
    lat_recv: int = 1                # [假设] 链路收到 -> 上 stream
    lat_sxm: int = 2                 # [假设] SXM 置换 / 转置输出延迟
    sxm_perms_per_cycle: int = 8     # [假设] 每个 SXM 每拍最多做几次 lane 置换
    sxm_rows_per_cycle: int = 8      # [假设] 转置器每拍最多写入 / 读出几行
    n_idx_regs: int = 64             # [假设] 每片索引/gate 寄存器个数(MoE 路由用)
    chips_per_node: int = 8          # [论文] GroqNode 8 片全互联
    c2c_gbps: float = 15.0           # [论文] RealScale:每链路每方向 15 GB/s 有效带宽
    c2c_latency_ns: float = 500.0    # [假设] 单跳链路延迟(RealScale 称 264 片系统端到端约 1.8 us)

    def with_(self, **kw) -> "Target":
        return replace(self, **kw)

    # ---------------- 版图 ----------------
    @property
    def width(self) -> int:
        return 2 * self.mem_slices_per_side + 5

    @property
    def vxm_pos(self) -> int:
        return self.mem_slices_per_side + 2

    @property
    def n_planes(self) -> int:
        return 2 * self.mxm_planes_per_side

    def slices(self, side: str) -> list[str]:
        return [f"{side}{i}" for i in range(self.mem_slices_per_side)]

    def plane_side(self, plane: int) -> str:
        return "W" if plane < self.mxm_planes_per_side else "E"

    def link_pos(self, link: int) -> int:
        return 1 if link % 2 == 0 else self.width - 2

    def unit_pos(self, unit: str) -> int:
        if unit == "VXM":
            return self.vxm_pos
        if unit.startswith("MXM"):
            return 0 if self.plane_side(int(unit[3:])) == "W" else self.width - 1
        if unit.startswith("L"):
            return self.link_pos(int(unit[1:]))
        if unit.startswith("SXM"):
            return 1 if unit == "SXM_W" else self.width - 2
        side, idx = unit[0], int(unit[1:])
        return self.vxm_pos - 1 - idx if side == "W" else self.vxm_pos + 1 + idx

    def port_capacity(self) -> dict:
        """各单元每个发射端口每拍最多接受几条指令(调度器和模拟器共用)。"""
        return {"rd": self.mem_reads_per_cycle, "wr": self.mem_writes_per_cycle,
                "install": self.install_rows_per_cycle, "activate": 1, "mv": 1,
                "alu": self.vxm_alus, "tx": 1, "rx": 1, "perm": self.sxm_perms_per_cycle,
                "tload": self.sxm_rows_per_cycle, "temit": self.sxm_rows_per_cycle}

    # ---------------- 芯片间链路 ----------------
    @property
    def c2c_latency(self) -> int:
        return round(self.c2c_latency_ns * self.freq_ghz)

    @property
    def c2c_ser(self) -> int:
        """一个 320 B 向量占用链路的拍数(串行化时间)。"""
        return math.ceil(self.vl / (self.c2c_gbps / self.freq_ghz))

    def link_peer(self, chip: int, link: int):
        n, i = divmod(chip, self.chips_per_node)
        if link < self.chips_per_node - 1:
            return n * self.chips_per_node + (i + link + 1) % self.chips_per_node, self.chips_per_node - 2 - link
        if link == 7 and i == self.chips_per_node - 1:
            return (n + 1) * self.chips_per_node, 8
        if link == 8 and i == 0 and n > 0:
            return chip - 1, 7
        return None

    def find_link(self, a: int, b: int):
        for l in range(16):
            p = self.link_peer(a, l)
            if p is not None and p[0] == b:
                return l
        return None

    # ---------------- 其他 ----------------
    @property
    def sram_bytes(self) -> int:
        return 2 * self.mem_slices_per_side * self.mem_words * self.vl

    def cycles_to_us(self, cycles: int) -> float:
        return cycles / (self.freq_ghz * 1e3)
