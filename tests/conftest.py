import os
import sys

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))   # 仓库根目录:import tspc
sys.path.insert(0, HERE)                                         # 测试之间共用 helper
