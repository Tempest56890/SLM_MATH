# 在代码开头添加检查
from trl import GRPOConfig
import inspect
print(inspect.signature(GRPOConfig.__init__))