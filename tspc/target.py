"""硬件描述:编译器和模拟器共用的唯一参数来源。

做设计空间探索(DSE)时只改这里,例如 Target().with_(install_rows_per_cycle=16),
重新编译 + 重新模拟即可。标 [论文] 的取自 Groq 公开资料(ISCA'20/'22、RealScale 文档),
标 [假设] 的是没有公开数据、需要按你自己的设计填写的值。

一维版图(从西到东, 位置下标):
    0: MXM_W (plane 0..P-1)   1: SXM_W(保留)
    2 .. n+1:   MEM_W{n-1} .. MEM_W0      (W0 紧挨 VXM)
    n+2:        VXM
    n+3 .. 2n+2: MEM_E0 .. MEM_E{n-1}
    2n+3: SXM_E(保留)   2n+4: MXM_E (plane P..2P-1)
stream 上的数据每拍移动一个位置;东向 dir=+1,西向 dir=-1。
"""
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
    vxm_alus: int = 16               # [论文] VXM 每拍最多 16 条向量指令
    mem_reads_per_cycle: int = 1     # [假设] 每个 slice 每拍 1 读
    mem_writes_per_cycle: int = 1    # [假设] 每个 slice 每拍 1 写
    lat_mem_read: int = 3            # [假设] SRAM 读出 -> 上 stream
    lat_vxm: int = 4                 # [假设] VXM 运算延迟
    lat_mxm: int = 24                # [假设] MXM 输入向量 -> 输出结果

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

    def unit_pos(self, unit: str) -> int:
        if unit == "VXM":
            return self.vxm_pos
        if unit.startswith("MXM"):
            return 0 if self.plane_side(int(unit[3:])) == "W" else self.width - 1
        side, idx = unit[0], int(unit[1:])
        return self.vxm_pos - 1 - idx if side == "W" else self.vxm_pos + 1 + idx

    def port_capacity(self) -> dict:
        """各单元每个发射端口每拍最多接受几条指令(调度器和模拟器共用)。"""
        return {"rd": self.mem_reads_per_cycle, "wr": self.mem_writes_per_cycle,
                "install": self.install_rows_per_cycle, "activate": 1, "mv": 1,
                "alu": self.vxm_alus}

    @property
    def sram_bytes(self) -> int:
        return 2 * self.mem_slices_per_side * self.mem_words * self.vl

    def cycles_to_us(self, cycles: int) -> float:
        return cycles / (self.freq_ghz * 1e3)
