"""一次运行回归测试和本地工作台。"""
import sys
import unittest

from main import main
import test_system


if __name__ == '__main__':
    print(f'TraceLine | Python {sys.version.split()[0]}', flush=True)
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_system)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        sys.exit(1)
    print('全部检查通过，正在打开推理工作台。', flush=True)
    main()
