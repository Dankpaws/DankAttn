"""Run the C++ decoder harness without installing vision or HTTP dependencies."""
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def check_decoder(work):
    src = ROOT/"engine/nemochonk"
    request = (src/"serve.inc").read_text().split("static int serve(")[0]
    model = (src/"nemochonk.mm").read_text()
    config = (src.parent/"core/config.h").read_text()
    env = config[config.index("inline const char* env_raw_alias"):config.index("inline bool env_set_alias")]
    (work/"decoder_env.inc").write_text(env)
    main = (src/"main.mm").read_text()
    check = main[main.index("static int resume_check("):].split("\n}\n", 1)[0] + "\n}\n"
    sizing = model[model.index("static size_t prompt_slot_count("):model.index("Model::Impl::Impl(")]
    prompt = model[model.index("size_t Model::prompt_slots("):model.index("void Model::reset(")]
    state_and_validate = model[model.index("void Model::save("):model.index("void Model::step(")]
    methods = model[model.index("Tokens Model::draft_multi("):].split("} // namespace")[0]
    (work/"decoder_methods.inc").write_text(request + sizing + prompt + state_and_validate + methods.replace("@autoreleasepool", "") + check)
    exe = work/"decoder"
    subprocess.run([os.environ.get("CXX") or "c++", "-std=c++20", "-I", ROOT, "-I", work,
                    ROOT/"tests/nemochonk_decoder.cpp", "-o", exe], check=True)
    subprocess.run([exe], check=True, stdout=subprocess.DEVNULL, cwd=work)


def check_batch_head(work):
    shader = (ROOT/"engine/kernels/nemochonk_gdp_q8.metal").read_text()
    shader = shader.replace("threadgroup Partial* tmp", "Partial* tmp").replace("threadgroup NcWinner* tmp", "NcWinner* tmp")
    # Exclude unrelated matmul kernels and the Metal tensor headers.
    (work/"w8_head.inc").write_text(
        shader[:shader.index("template<uint Rows>")] +
        shader[shader.index("template<bool Indexed, typename Partial>"):shader.index("kernel void nc_w8_lmhead_argmax")] +
        shader[shader.index("kernel void nc_w8_batch_gather"):shader.index("struct NcBatchDraftRng")] +
        shader[shader.index("kernel void nc_w8_batch_final"):shader.index("#ifdef __METAL_VERSION__")])
    exe = work/"batch_head"
    subprocess.run([os.environ.get("CXX") or "c++", "-std=c++20", "-O2", "-Wno-attributes",
                    "-I", ROOT, "-I", work, ROOT/"tests/nemochonk_batch_head.cpp", "-o", exe], check=True)
    subprocess.run([exe], check=True, cwd=work)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        check_decoder(Path(tmp))
        check_batch_head(Path(tmp))
