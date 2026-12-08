# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Do Duy Bo (làm một mình) · Máy: laptop Intel Core i7-11800H, 16 GB RAM, NVIDIA RTX 3050 Ti Laptop 4 GB VRAM, Windows 11 · Engine + phiên bản: llama.cpp b13070 (commit b40e0def7, bản build sẵn Windows **Vulkan**, chỉ bật GPU NVIDIA bằng `GGML_VK_VISIBLE_DEVICES=1`)
Model: Qwen3-0.6B (tier smoke: BF16 tải về, tự `llama-quantize` ra Q8_0 và Q4_K_M; nhỏ hơn Qwen3-8B của đề) · Ngày đo: 08/12/2026

## Khuyến nghị

Dùng llama-server với **Qwen3-0.6B-Q8_0**, **`-np 1`**, prompt đặt khối system + tool cố định ở đầu (bố cục A). Ở SLO TTFT p95 ≤ 2 s, knee của `-np 1` là **5.0** req/s (`-np 2`: 2.0, `-np 4`: 3.0, `-np 8`: 0.25), goodput cao nhất 3,73 req/s. Q8_0 **qua** gate (KLD 0,0008, top-1 97,4 %, 23/30 câu); Q4_K_M nhanh hơn 19 % ở decode nhưng **trượt** cả cửa 1 lẫn cửa 3, nên không ship Q4_K_M.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-0.6B-Q8_0.gguf | `results/quant.json` |
| Số slot (-np) | 1 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 5.0 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | |

## 1 · KV calculator

Công thức: bytes/token = 2 (K và V) × layers × kv_heads × head_dim × 2 byte (f16). Qwen3-0.6B và 1.7B: **114.688 B** (28 × 8 × 128); 4B và 8B: **147.456 B** (36 × 8 × 128); 14B: **163.840 B** (40 × 8 × 128).
Đối chiếu với llama-server (`-v`, `-c 4096`, `-np 1`, Qwen3-0.6B-Q4_K_M): KV f16 tính 448,00 MiB, server báo 448,00 MiB; KV q8_0 tính 238,00 MiB, server báo 238,00 MiB. **Lệch 0,00 %**: Qwen3 là attention GQA chuẩn, không sliding window, không layer tuyến tính, nên công thức đúng nguyên; q8_0 tốn 34 byte cho mỗi khối 32 giá trị (8,5 bit/giá trị).

Số này cũng giải thích `-np 8` ở mục 4: `-c 32768` cần 3.584 MiB KV, cộng model thì vượt 3,4 GB VRAM còn trống, nên llama-server tự fit bằng cách đưa **0/29 layer** lên GPU. Trích log `llama-server -m Qwen3-0.6B-Q8_0.gguf -c 32768 -np 8 -v` (log không commit):

```
llama_kv_cache: size = 3584.00 MiB (  4096 cells,  28 layers,  8/8 seqs), K (f16): 1792.00 MiB, V (f16): 1792.00 MiB
common_params_fit_impl: projected to use 4214 MiB of device memory vs. 3365 MiB of free device memory
common_params_fit_impl: cannot meet free memory target of 1024 MiB, need to reduce device memory by 1872 MiB
load_tensors: offloaded 0/29 layers to GPU
```

## 2 · Thứ tự prompt

**Dự đoán (ghi trước khi chạy, 08/12/2026 17:45):** A lấy gần hết ~3k token từ cache (cache_n ≈ 2.9k, prompt_n chỉ vài chục token) nên TTFT thấp nhất. B·reuse 0: giờ đổi ở token đầu nên cache_n ≈ 0, mỗi lượt prefill lại toàn bộ, TTFT cao nhất. B·reuse 256: theo README, reuse không bỏ qua được token mới của prompt nên dự đoán vẫn ≈ B·reuse 0.

Kết quả, 20 lượt, `-np 1`, `-c 8192`:

| Biến thể | TTFT trung vị | prompt_n trung vị | cache_n trung vị |
|---|---|---|---|
| A · reuse 0 | **25 ms** | 42 | 2.990 |
| B · reuse 0 | **533 ms** | 3.018 | 14 |
| B · reuse 256 | **502 ms** | 3.018 | 14 |

Dự đoán đúng cả ba. B chậm hơn A khoảng 21 lần; đọc `cache_n` thấy rõ lý do: B chỉ khớp 14 token đầu (khung chat template trước dòng giờ), phần còn lại 3.018 token tính lại mỗi lượt. `--cache-reuse 256` không đổi `cache_n`/`prompt_n`; chênh 533 → 502 ms là nhiễu giữa hai lần khởi động server, không phải cache.

`--trim-demo` (prompt mới bỏ một đoạn ghi chú ở đầu, không đổi token): reuse 0 → prompt_n 3.000, cache_n 3; reuse 256 → prompt_n 1, cache_n 3.002, tức reuse **có** lấy lại được KV. Nhưng TTFT trên máy này không giảm (538 ms vs 553 ms, `prompt_ms` 378 vs 410): việc dịch KV (xoay lại RoPE cho ~3.000 token × 28 layer) với model 0,6B trên Vulkan tốn ngang prefill lại. Đây chỉ là một mẫu mỗi bên, chúng tôi không đo thêm để tách nguyên nhân.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo, `file_edited` lưu trong `results/quant.json`): mean KLD ≤ 0,05; trùng token đầu ≥ 90 %; tụt điểm tiếng Việt ≤ 5 điểm % so với bản lớn nhất (BF16). Lý do: KLD 0,05 và 90 % top-1 là mức phân phối quant còn gần bản 16 bit; trợ lý vận hành chỉ chịu mất tối đa 5 điểm trên 30 task.

Base logits tự tính từ Qwen3-0.6B-BF16 (8 chunk × 512 token, `data/logix/kld_text.txt`). `llama-bench` pp512 / tg128, lặp 5 lần, mean ± stddev:

| Bản | GiB | tg128 t/s | pp512 t/s | mean KLD | top-1 % | PPL(Q)/PPL(base) | VN /30 | Gate |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B-Q4_K_M | 0.37 | 242.2 ± 2.8 | 9298 ± 386 | 0.0575 | 85.3 | 1.041 | 16 | **trượt** (cửa 1 và 3) |
| Qwen3-0.6B-Q8_0 | 0.60 | 203.5 ± 1.3 | 9477 ± 16 | 0.0008 | 97.4 | 0.999 | 23 | qua |
| Qwen3-0.6B-BF16 | 1.12 | 129.2 ± 0.5 | 7307 ± 429 | 0 | 100.0 | 1.000 | 22 | qua (tham chiếu) |

Quant tăng tốc **decode** rõ (129,2 → 203,5 → 242,2 t/s) vì mỗi token phải đọc ít byte trọng số hơn, nhưng không tỉ lệ thuận: file nhỏ đi 3 lần (1,12 → 0,37 GiB) mà decode chỉ nhanh 1,87 lần; chúng tôi đoán (chưa đo) là vì với model 0,6B phần chi phí cố định (đọc KV, khởi chạy kernel, lớp embedding/output lớn của vocab 151k) chiếm tỉ trọng đáng kể. **Prefill** Q4_K_M và Q8_0 gần như bằng nhau (9.298 vs 9.477 t/s, trong mức lệch chuẩn), tức hạ từ 8 xuống ~4,5 bit không làm prefill nhanh thêm vì prefill bị giới hạn bởi tính toán. BF16 prefill chậm hơn ~22 %: trên máy này kernel BF16 của Vulkan chậm hơn kernel lượng tử, nên khác với kỳ vọng "quant không tăng tốc prefill" ở bước BF16 → Q8_0. Q4_K_M tụt 20 điểm (16/30 so với 22/30) và trượt cả hai cửa. Q8_0 hơn BF16 một câu: 30 câu không đủ phân biệt chênh ±1.

![Quant ladder](../results/quant.svg)

## 4 · Knee

SLO ghi trước khi đo: TTFT p95 ≤ 2 s, ITL ≤ 100 ms. Tải **open-loop Poisson** (`steps/4_sweep.py`), 20 request mỗi mức, cùng seed 22 cho mọi mức và mọi `-np` (một chuỗi đến, chỉ nén nhanh hơn), prompt ~3k token prefix chung, `--n-predict 32` với `ignore_eos`, `-c = 4096 × -np`, warm-up mọi slot trước khi đo. Model Q8_0 (bản qua gate). Dải rate cố định 0,25 / 0,5 / 1 / 2 / 3 / 4 / 5 / 6 / 8 req/s (`--stop-factor 10` để mỗi đường có đủ ≥ 4 mức; lần chạy đầu với rate tự chọn dừng quá sớm ở `-np 4`/`8`, cho cùng kết luận: knee `-np 1` 5,08).

| -np | p95 TTFT theo rate (req/s → s) | Knee (req/s) | Goodput max | ITL p50 |
|---|---|---|---|---|
| 1 | 0,25 → 0,31 · 1 → 0,49 · 2 → 0,42 · 3 → 0,60 · 4 → 0,79 · 5 → 1,30 · 6 → 1,67 (hàng chờ dài ra) · 8 → 2,40 | **5.0** | 3,73 | 7–10 ms |
| 2 | 0,25 → 0,34 · 1 → 0,49 · 2 → 1,33 · 3 → 4,06 · 4 → 2,05 · 5 → 3,03 · 6 → 5,17 | **2.0** | 2,40 | 10–16 ms |
| 4 | 0,25 → 0,31 · 1 → 1,41 · 2 → 1,51 · 3 → 1,96 · 4 → 4,94 · 5 → 4,86 | **3.0** | 2,02 | 16–39 ms |
| 8 | 0,25 → 1,45 · 0,5 → 2,83 · 1 → 15,55 · 2 → 18,82 · 3 → 20,77 | **0.25** | 0,16 | 75–379 ms |

Knee đọc là rate cao nhất có p95 TTFT ≤ 2 s **và** hàng chờ không dài ra (ở `-np 1` mức 6 có p95 1,67 s nhưng hàng chờ đang dài ra nên không tính). Khác số mẫu của GV (`-np 2` thắng trên M4), thêm slot **không** giúp trên máy này (chúng tôi không ghi dự đoán cho phần này trước khi đo). Với model 0,6B, một slot đã dùng gần hết GPU 3050 Ti, nên mỗi slot thêm chỉ làm mỗi bước decode chậm hơn (ITL p50 7–10 → 10–16 → 16–39 ms) mà không xong thêm request nào mỗi giây (goodput max 3,73 → 2,40 → 2,02). `-np 8` vỡ hẳn: KV 3.584 MiB không vừa VRAM, model chạy CPU (ITL p50 75–379 ms, vượt cả SLO ITL; goodput chỉ 0,16 ở 0,25 req/s). Ở `-np 2`, mức 3 có p95 4,06 s nhưng mức 4 lại 2,05 s: răng cưa của 20 request; chúng tôi lấy knee bảo thủ là 2,0.

![Knee](../results/sweep.svg)

## Giới hạn

- Model 0,6B, không phải 8B của đề; với 8B (5 GB Q4_K_M) model không vừa 4 GB VRAM, mỗi request lâu hơn nhiều nên knee thấp hơn hẳn và thứ tự các `-np` có thể khác.
- Engine là bản Vulkan, không phải CUDA; số tốc độ (đặc biệt BF16) có thể khác với bản CUDA trên cùng GPU.
- Laptop Windows có app khác chạy nền (Ollama, trình duyệt); GPU laptop có thể hạ xung khi nóng. Chỉ nên so trong cùng một lượt đo.
- 20 request mỗi mức rate là ít: p95 của 20 giá trị là giá trị thứ 19, nên có răng cưa (như `-np 2`: mức 3 có p95 4,06 s, mức 4 lại 2,05 s).
- Base logits KLD chỉ 8 chunk × 512 token văn bản LogiX tự sinh; 30 task tiếng Việt chỉ đủ thấy chênh lệch lớn.
- Thí nghiệm trim-demo chỉ một mẫu mỗi bên. Cửa 2 (context dài) chưa đo.
- `servekit/server.py`: trên Windows `Popen.send_signal(SIGINT)` báo lỗi nên đã sửa thành `terminate()` khi tắt server; không ảnh hưởng số đo.
