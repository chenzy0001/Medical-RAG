import json
import os
import logging
import shutil
import subprocess
import time
import zipfile
import io
from pathlib import Path
from typing import Tuple
import httpx
from knowledge.processor.import_process.base import BaseNode, setup_logging
from knowledge.processor.import_process.state import ImportGraphState
from knowledge.processor.import_process.exceptions import ValidationError, FileProcessingError, PdfConversionError
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)


class PdfToMdNode(BaseNode):
    """pdf转换md节点 — 支持本地 CLI 和远程 API 两种模式"""
    name = "pdf_to_md_node"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        # 1. 对参数校验
        import_file_path, file_dir_path = self._validate_state_inputs_path(state)

        # 2. 根据配置选择解析模式
        mineru_mode = os.getenv("MINERU_MODE", "remote").lower()
        if mineru_mode == "local":
            self._execute_mineru_local(import_file_path, file_dir_path)
        else:
            self._execute_mineru_remote(import_file_path, file_dir_path)

        # 3. 获取md的path
        md_path = self._get_md_paths(import_file_path, file_dir_path)

        # 4. 更新state
        state['md_path'] = md_path
        return state

    def _validate_state_inputs_path(self, state: ImportGraphState) -> Tuple[Path, Path]:
        self.log_step("step1", "对状态的路径输入参数做校验")

        import_file_path = state.get('import_file_path', '')
        file_dir = state.get('file_dir', '')

        if not import_file_path:
            raise ValidationError("解析的文件不存在", self.name)

        import_file_path_opj = Path(import_file_path)
        if not import_file_path_opj.exists():
            raise FileProcessingError("解析的文件路径不存在", self.name)

        if not file_dir:
            file_dir = import_file_path_opj.parent

        file_dir_path_obj = Path(file_dir)
        self.logger.info(f"上传文件的路径:{import_file_path}")
        self.logger.info(f"输出的目录:{file_dir}")

        return import_file_path_opj, file_dir_path_obj

    # ------------------------------------------------------------------
    # 本地 CLI 模式
    # ------------------------------------------------------------------
    def _execute_mineru_local(self, import_file_path: Path, file_dir_path: Path):
        """通过本地 mineru CLI 命令解析 PDF"""
        self.log_step("step2", "执行MinerU本地CLI解析PDF")

        cmd = [
            "mineru",
            "-p",
            str(import_file_path),
            "-o",
            str(file_dir_path),
            "--source",
            "local",
        ]

        process_start_time = time.time()
        proc = subprocess.Popen(
            args=cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            errors="replace",
            text=True,
            encoding="utf-8",
            bufsize=1,
        )

        for line in proc.stdout:
            self.logger.info(f"执行MinerU产生的日志：{line}")

        processed_code = proc.wait()

        process_end_time = time.time()
        if processed_code == 0:
            self.logger.info(
                f"MinerU成功解析PDF文件：{import_file_path.name} 耗时:{process_end_time - process_start_time:.2f}s")
        else:
            self.logger.error(f"MinerU解析PDF文件：{import_file_path.name}失败")
            raise PdfConversionError("MinerU本地CLI解析PDF失败", self.name)

    # ------------------------------------------------------------------
    # 远程 API 模式 (v4 batch upload → full ZIP: markdown + images)
    # ------------------------------------------------------------------
    def _execute_mineru_remote(self, import_file_path: Path, file_dir_path: Path):
        """
        通过 MinerU REST API v4 解析 PDF（含图片）：
        1. POST /file-urls/batch      → 获取 batch_id + 预签名上传 URL
        2. PUT 上传 PDF 到 OSS        → 系统自动提交提取任务
        3. GET  轮询 /extract-results/batch/{batch_id}  → 等待完成
        4. 下载 full_zip_url ZIP 并解压到输出目录（含 markdown + images/）
        """
        self.log_step("step2", "执行MinerU远程API解析PDF")

        api_base = os.getenv("MINERU_API_BASE", "").rstrip("/")
        api_token = os.getenv("MINERU_API_TOKEN", "")

        if not api_base or not api_token:
            raise PdfConversionError("MinerU API 未配置 (MINERU_API_BASE / MINERU_API_TOKEN)", self.name)

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_token}",
        }

        file_name = import_file_path.name
        data_id = import_file_path.stem

        start_time = time.time()

        with httpx.Client(timeout=120.0) as client:
            # Step 1: 获取上传地址
            self.logger.info(f"[MinerU] Step 1: 获取上传地址 for {file_name}")
            resp = client.post(
                f"{api_base}/file-urls/batch",
                headers=headers,
                json={
                    "files": [{"name": file_name, "data_id": data_id}],
                    "model_version": "vlm",
                },
            )
            resp.raise_for_status()
            result = resp.json()

            if result.get("code") != 0:
                raise PdfConversionError(f"MinerU 获取上传地址失败: {result.get('msg')}", self.name)

            batch_id = result["data"]["batch_id"]
            upload_url = result["data"]["file_urls"][0]
            self.logger.info(f"[MinerU] batch_id: {batch_id}")

            # Step 2: 上传文件（系统自动提交提取任务）
            self.logger.info(f"[MinerU] Step 2: 上传文件 {file_name}")
            with open(import_file_path, "rb") as f:
                put_resp = client.put(upload_url, content=f.read())
                put_resp.raise_for_status()
            self.logger.info("[MinerU] 文件上传成功，等待系统提交提取任务")

            # Step 3: 轮询批次结果
            self.logger.info("[MinerU] Step 3: 轮询提取结果")
            max_wait = 600
            poll_interval = 5
            poll_start = time.time()
            full_zip_url = None

            while True:
                elapsed = time.time() - poll_start
                if elapsed > max_wait:
                    raise PdfConversionError(f"MinerU 任务超时 ({max_wait}s), batch_id: {batch_id}", self.name)

                batch_resp = client.get(
                    f"{api_base}/extract-results/batch/{batch_id}",
                    headers=headers,
                )
                batch_resp.raise_for_status()
                batch_data = batch_resp.json()

                extract_results = batch_data.get("data", {}).get("extract_result", [])
                if extract_results:
                    first_result = extract_results[0]
                    state = first_result.get("state", "")
                    self.logger.info(f"[MinerU] 任务状态: {state} ({elapsed:.0f}s)")

                    if state == "done":
                        full_zip_url = first_result.get("full_zip_url", "")
                        break
                    if state == "failed":
                        err_msg = first_result.get("err_msg", "未知错误")
                        raise PdfConversionError(f"MinerU 提取失败: {err_msg}", self.name)

                time.sleep(poll_interval)

            # Step 4: 下载 ZIP 并解压到输出目录
            if not full_zip_url:
                raise PdfConversionError("MinerU 提取完成但未返回下载链接", self.name)

            self.logger.info(f"[MinerU] Step 4: 下载结果 ZIP {full_zip_url[:80]}...")

            output_dir = file_dir_path / import_file_path.stem
            output_dir.mkdir(parents=True, exist_ok=True)

            dl_resp = client.get(full_zip_url)
            dl_resp.raise_for_status()

            zf = zipfile.ZipFile(io.BytesIO(dl_resp.content))
            zf.extractall(output_dir)
            zf.close()

            # ZIP 内的 full.md 需重命名到 hybrid_auto/{name}.md 以匹配下游节点路径
            src_md = output_dir / "full.md"
            if src_md.exists():
                target_dir = output_dir / "hybrid_auto"
                target_dir.mkdir(parents=True, exist_ok=True)
                target_md = target_dir / f"{import_file_path.stem}.md"
                shutil.move(str(src_md), str(target_md))

                # images 目录也需要移到 hybrid_auto 下（如果 ZIP 中 images 在根目录）
                src_images = output_dir / "images"
                target_images = target_dir / "images"
                if src_images.exists() and not target_images.exists():
                    shutil.move(str(src_images), str(target_images))

            self.logger.info(f"[MinerU] 结果已解压到 {output_dir}")

        elapsed_total = time.time() - start_time
        self.logger.info(f"[MinerU] PDF解析完成: {file_name} 耗时: {elapsed_total:.2f}s")

    def _get_md_paths(self, import_file_path: Path, file_dir_path: Path):
        file_name = import_file_path.stem
        md_path = file_dir_path / file_name / "hybrid_auto" / f"{file_name}.md"
        return str(md_path)


if __name__ == '__main__':
    setup_logging()
    pdf_to_md_node = PdfToMdNode()
    pdf_to_md_node_init_state = {
        "import_file_path": r"E:\SGG\medical\shopkeeper_brain\knowledge\test\万用表的使用_origin.pdf",
        "file_dir": r"E:\SGG\medical\shopkeeper_brain\docs\result"
    }
    processed_result = pdf_to_md_node.process(pdf_to_md_node_init_state)
    print(json.dumps(processed_result, indent=4, ensure_ascii=False))
