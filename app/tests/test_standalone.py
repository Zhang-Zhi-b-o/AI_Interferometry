"""Regression checks for using app without the original repository."""
import ast
from pathlib import Path

from app.core.config import ROOT, load_config
from app.services.knowledge_corpus import SOURCES, KB_DIR, GUIDE_DIR


def test_resources_are_bundled_inside_app():
    assert ROOT == Path(__import__('app').__file__).resolve().parent
    assert (ROOT / 'config.v2.yaml').is_file()
    assert load_config().model_path.is_file()
    for name in ('PP-OCRv6_rec_small.onnx', 'PP-OCRv6_det_small.onnx',
                 'ch_ppocr_mobile_v2.0_cls_mobile.onnx'):
        assert (ROOT / 'models/micrometer' / name).is_file()
    assert all((ROOT / relative).parent.is_dir() for _, relative in SOURCES)
    assert list(KB_DIR.glob('*.md'))
    assert list(GUIDE_DIR.glob('*.md'))


def test_no_imports_from_original_src_package():
    for path in ROOT.rglob('*.py'):
        if {'tests', 'build', '.venv'}.intersection(path.relative_to(ROOT).parts):
            continue
        tree = ast.parse(path.read_text(encoding='utf-8-sig'))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert node.module != 'src' and not (node.module or '').startswith('src.'), path
            elif isinstance(node, ast.Import):
                assert all(alias.name != 'src' and not alias.name.startswith('src.')
                           for alias in node.names), path


def test_built_corpus_has_no_school_content():
    """构建后的语料不得含任何学校信息，且介质片默认知识必须入库。"""
    from app.services.knowledge_corpus import build, has_school_content, school_text

    data = build()
    assert data["chunks"], "语料不应为空"
    assert [chunk["id"] for chunk in data["chunks"]
            if has_school_content(school_text(chunk))] == []
    assert any("介质片" in chunk["text"] for chunk in data["chunks"])
    assert any("电机应反转" in chunk["text"] for chunk in data["chunks"])
    assert any("2(n−1)e" in chunk["text"] for chunk in data["chunks"])


def test_school_blocklist_matches_variants():
    from app.services.knowledge_corpus import has_school_content

    assert has_school_content("哈尔滨工业大学 实验报告")
    assert has_school_content("哈 工 大 物理 学院")
    assert has_school_content("contact: someone@bit.edu.cn")
    assert has_school_content("see the HIT lab manual")
    assert not has_school_content("white light interference fringes")
    assert not has_school_content("动镜靠近分束镜，条纹回到中心")
