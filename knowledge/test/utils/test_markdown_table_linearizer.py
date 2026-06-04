"""
MarkdownTableLinearizer 单元测试

测试表格线性化功能，包括：
- 简单 Markdown 表格
- K-V 键值对表格
- HTML rowspan/colspan 合并单元格
- 交叉表头表格
- 边界情况处理
"""

import os
import re
import pytest

# 确保可以导入 utils 模块
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from knowledge.utils.markdown_util import MarkdownTableLinearizer


# ============================================================================
# 测试数据路径
# ============================================================================
TEST_DATA_DIR = os.path.join(os.path.dirname(__file__), "test_data")
TEST_TABLES_FILE = os.path.join(TEST_DATA_DIR, "test_tables.md")


# ============================================================================
# 测试夹具 (Fixtures)
# ============================================================================
@pytest.fixture
def test_tables_content():
    """读取测试表格文件内容"""
    with open(TEST_TABLES_FILE, "r", encoding="utf-8") as f:
        return f.read()


# ============================================================================
# 基础功能测试
# ============================================================================
class TestSimpleMarkdownTable:
    """T1: 简单 Markdown 表格测试"""

    def test_simple_md_table(self):
        """验证简单 3x3 Markdown 表格能正确转换为列表格式"""
        md_table = """
| 设备   | 电压量程     | 精度   |
|--------|--------------|--------|
| 万用表 | 200mV-1000V  | ±0.5%  |
| 示波器 | 100MHz      | ±1%    |
| 电源   | 0-30V       | ±0.1%  |
"""
        result = MarkdownTableLinearizer.process(md_table)

        # 验证输出包含列表项格式
        assert "- 【" in result, "输出应包含 '- 【' 列表格式"
        assert "万用表" in result, "输出应包含 '万用表'"
        assert "示波器" in result, "输出应包含 '示波器'"
        assert "电源" in result, "输出应包含 '电源'"

        # 验证属性被正确描述
        assert "电压量程为" in result, "应包含 '电压量程为' 属性描述"


class TestKVTable:
    """T2: K-V 键值对表格测试"""

    def test_kv_table(self):
        """T2: 验证 2 列 K-V 表格输出正确格式"""
        md_table = """
| 参数   | 值        |
|--------|-----------|
| 品牌   | 福禄克    |
| 型号   | F117C     |
| 量程   | 200mV-1000V |
"""
        result = MarkdownTableLinearizer.process(md_table)

        # K-V 表格格式（带表头信息）: "- 【值】：属性为值" 或 "- 【行头】(对应列头)：属性为值"
        # 由于有表头行（参数/值），实际输出会是 "- 【品牌】(对应参数)：值为福禄克。"
        assert "福禄克" in result, "K-V 值应被保留"
        assert "F117C" in result, "K-V 值应被保留"
        # 验证输出是列表格式
        assert "- 【" in result, "输出应包含列表格式 '- 【'"


# ============================================================================
# HTML 表格测试
# ============================================================================
class TestHTMLTable:
    """HTML 表格测试组"""

    def test_html_rowspan(self):
        """T3: 验证 rowspan 合并单元格被正确展开"""
        html_table = """
<table>
<tr><th>设备分类</th><th>设备名称</th><th>主要参数</th></tr>
<tr><td rowspan="2">测量仪器</td><td>万用表</td><td>电压: 200mV-1000V</td></tr>
<tr><td>示波器</td><td>带宽: 100MHz</td></tr>
<tr><td rowspan="2">电源设备</td><td>直流电源</td><td>电压: 0-30V</td></tr>
<tr><td>交流电源</td><td>电压: 0-220V</td></tr>
</table>
"""
        result = MarkdownTableLinearizer.process(html_table)

        # 验证 rowspan 展开的内容
        assert "测量仪器" in result, "rowspan 展开后的分类应保留"
        assert "万用表" in result, "展开后应包含 '万用表'"
        assert "示波器" in result, "展开后应包含 '示波器'"
        assert "电源设备" in result, "rowspan 展开后的分类应保留"

    def test_html_colspan(self):
        """T4: 验证 colspan 合并单元格被正确处理"""
        html_table = """
<table>
<tr><th colspan="2">万用表参数</th></tr>
<tr><td>型号</td><td>F117C</td></tr>
<tr><td>直流电压</td><td>200mV-1000V</td></tr>
</table>
"""
        result = MarkdownTableLinearizer.process(html_table)

        # 验证 colspan 合并后表头信息保留
        assert "万用表参数" in result, "colspan 合并的表头应保留"
        assert "F117C" in result, "数据行应保留"

    def test_cross_header_table(self):
        """T5: 验证交叉表头（左上角为空）被正确识别为表头"""
        md_table = """
|        | 量程A    | 量程B    |
|--------|----------|----------|
| 万用表 | 200mV    | 1000V    |
| 示波器 | 100MHz   | 500MHz   |
"""
        result = MarkdownTableLinearizer.process(md_table)

        # 左上角为空时应识别为表头行
        assert "万用表" in result, "应包含 '万用表'"
        assert "量程A" in result, "应包含 '量程A'"
        assert "量程B" in result, "应包含 '量程B'"


# ============================================================================
# 边界情况测试
# ============================================================================
class TestEdgeCases:
    """边界情况测试组"""

    def test_empty_md_table(self):
        """T6: 空表格返回空字符串"""
        empty_table = ""
        result = MarkdownTableLinearizer.process(empty_table)
        assert result == "", "空内容应返回空字符串"

    def test_no_table_content(self):
        """T7: 无表格内容应原样保留"""
        text = "这是一段普通的文本，不包含任何表格。"
        result = MarkdownTableLinearizer.process(text)
        assert result == text, "无表格内容应原样保留"

    def test_mixed_content(self):
        """T8: 混合内容（HTML表格 + Markdown表格 + 文本）"""
        content = """
这是普通文本段落。

| 设备   | 参数     |
|--------|----------|
| 万用表 | 200mV    |

这是另一个段落。

<table>
<tr><th>设备</th><th>值</th></tr>
<tr><td>示波器</td><td>100MHz</td></tr>
</table>

结束段落。
"""
        result = MarkdownTableLinearizer.process(content)

        # 验证两种表格都被转换
        assert "万用表" in result, "Markdown 表格应被转换"
        assert "示波器" in result, "HTML 表格应被转换"
        # 验证普通文本被保留
        assert "普通文本段落" in result, "普通文本应被保留"
        assert "结束段落" in result, "普通文本应被保留"

    def test_special_characters_filtering(self):
        r"""T9: 验证特殊占位符（- / \ 无）被正确过滤"""
        md_table = """
| 参数     | 值1   | 值2   |
|----------|-------|-------|
| 万用表   | -     | /     |
| 示波器   | \\     | 无    |
| 电源     | 正常  | 正常  |
"""
        result = MarkdownTableLinearizer.process(md_table)

        # 占位符不应出现在属性值中
        lines = result.split("\n")
        for line in lines:
            if "万用表" in line or "示波器" in line:
                # 不应包含被过滤的占位符作为属性值
                assert not re.search(r'：\s*[-/\\无]\s*[。]', line), \
                    f"占位符不应作为属性值: {line}"

    def test_null_content_handling(self):
        """T6b: None 内容处理"""
        result = MarkdownTableLinearizer.process(None)
        assert result is None or result == "", "None 内容应返回 None 或空字符串"

    def test_whitespace_only_table(self):
        """T6c: 仅包含空白的表格"""
        whitespace_table = """
|  |  |
|  |  |
"""
        result = MarkdownTableLinearizer.process(whitespace_table)
        # 空白表格应被处理，不应抛出异常
        assert isinstance(result, str), "空白表格应返回字符串"


# ============================================================================
# 文件集成测试
# ============================================================================
class TestFileIntegration:
    """文件集成测试组"""

    def test_from_file(self, test_tables_content):
        """T10: 从真实 Markdown 文件读取并验证转换"""
        # 验证文件被正确读取
        assert test_tables_content, "测试文件应包含内容"
        assert "| 设备" in test_tables_content, "文件应包含 '设备' 表格"
        assert "<table>" in test_tables_content, "文件应包含 HTML 表格"

        # 处理整个文件
        result = MarkdownTableLinearizer.process(test_tables_content)

        # 验证关键数据被转换
        assert "万用表" in result, "应包含 '万用表'"
        assert "示波器" in result, "应包含 '示波器'"
        assert "福禄克" in result, "应包含 '福禄克'"

        # 验证输出格式
        assert "- 【" in result, "输出应包含列表格式 '- 【'"

    def test_file_not_found(self):
        """T10b: 文件不存在时的错误处理"""
        with pytest.raises(FileNotFoundError):
            with open(os.path.join(TEST_DATA_DIR, "nonexistent.md"), "r") as f:
                f.read()


# ============================================================================
# 回归测试：确保现有功能不被破坏
# ============================================================================
class TestRegression:
    """回归测试：确保核心功能稳定"""

    def test_md_table_pattern_recognition(self):
        """验证 Markdown 表格正则能正确识别表格"""
        md_table = """
| A | B | C |
|---|---|---|
| 1 | 2 | 3 |
"""
        result = MarkdownTableLinearizer.process(md_table)
        assert "A" in result and "B" in result and "C" in result

    def test_html_table_pattern_recognition(self):
        """验证 HTML 表格正则能正确识别表格"""
        html_table = "<table><tr><td>A</td><td>B</td></tr></table>"
        result = MarkdownTableLinearizer.process(html_table)
        assert "A" in result or "B" in result

    def test_output_has_proper_format(self):
        """验证输出格式符合预期"""
        md_table = """
| 参数 | 值 |
|------|----|
| 品牌 | test |
"""
        result = MarkdownTableLinearizer.process(md_table)

        # 输出格式验证
        lines = [line for line in result.split("\n") if line.strip()]
        for line in lines:
            # 每个非空行应该是列表项格式
            if line.startswith("-"):
                assert "【" in line and "】" in line, \
                    f"列表项应包含【】：{line}"


# ============================================================================
# 性能测试（可选）
# ============================================================================
class TestPerformance:
    """性能测试（可选，用于大表格场景）"""

    def test_large_table_performance(self):
        """验证大表格处理不会超时"""
        # 生成一个较大的表格（100 行）
        rows = "\n".join([f"| 设备{i} | 参数{i} | 值{i} |" for i in range(100)])
        md_table = f"""
| 设备 | 参数 | 值 |
|------|------|-----|
{rows}
"""
        import time
        start = time.time()
        result = MarkdownTableLinearizer.process(md_table)
        elapsed = time.time() - start

        # 处理应在合理时间内完成（5 秒）
        assert elapsed < 5, f"大表格处理耗时过长: {elapsed:.2f}秒"
        assert "设备0" in result, "大表格数据应被正确处理"


# ============================================================================
# 主入口（可选，用于直接运行测试）
# ============================================================================
if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
