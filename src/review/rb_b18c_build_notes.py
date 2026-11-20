"""Build 92_references/notes/*.md from references.bib + the Europe PMC identifier table.

Batch D rider (2026-11-12). The notes are generated rather than hand-typed so that every
identifier, journal and year is guaranteed to match references.bib; the scholarly content
(what each reference supports in the manuscript, and which reviewer item it answers) lives
in the ANNOTATIONS table below and is the only hand-authored part.

Inputs
  docs/references.bib                  authoritative bibliography
  outputs/05_review_response/B18b_pmid_lookup.tsv   key -> PMID/PMCID/OA (Europe PMC)

Outputs
  92_references/notes/<theme>.md          one file per theme
  92_references/notes/README.md           index of themes with counts

Idempotent: rerunning rewrites the same files from the same inputs.
"""

from __future__ import annotations

import pathlib
import sys

import pandas as pd

_SCRIPT = pathlib.Path(__file__).resolve()
_SCRIPTS = _SCRIPT.parents[1]
sys.path.insert(0, str(_SCRIPTS))
sys.path.insert(0, str(_SCRIPT.parent))

from utils import paths as P  # noqa: E402

import rb_b18_references as R  # noqa: E402

NOTES = P.ROOT / "92_references" / "notes"
IDS = P.OUTPUT_DIR / "05_review_response" / "B18b_pmid_lookup.tsv"

# theme -> (title, lead paragraph, [(key, what it supports)])
THEMES: dict[str, tuple[str, str, list[tuple[str, str]]]] = {
    "01_compositional_data": (
        "Compositional data, CLR/ILR and differential abundance",
        "支撑 P2-M3（CLR 闭合导致 1 个自由度、主结果重构为 ILR balance）、P2-M4（CLR 不消除性别轴，"
        "而是把它重新分配到其他主成分）、P2-M8（三套 DA 方法的披露与 κ 口径）。稿件对应位置："
        "§2.3 变换与组成性几何、§3.2 item 2（ILR balance 与组分/绝对量分解）、§3.5（DA 一致性与 κ）、"
        "§4.6 limitation 6（注释为 putatively）。",
        [
            ("Gloor_2017", "CLR 的组成性论证起点：微生物组数据是成分数据，闭合约束不可回避（§2.3 变换选择的依据）。"),
            ("Quinn_2019", "any-omics 成分分析的实操指南；把 CLR/ILR 的适用条件写进 Methods 的依据（§2.3、S-M.2.3）。"),
            ("Lin_2020", "ANCOM-BC 偏置校正框架；本稿 ANCOM-BC2 的母方法（§2.3、§3.5 DA 方法清单）。"),
            ("Lin_2023", "ANCOM-BC2 多组/协变量调整版本，`struc_zero` 与 `neg_lb` 两个开关的出处（§3.5 结构零披露句）。"),
            ("Fernandes_2014", "ALDEx2；本稿以「未做协变量调整的二元对比」定位该方法的依据（§3.5 披露句、§4.6）。"),
            ("Mallick_2021", "MaAsLin2 多变量关联框架（§3.5 DA 方法清单）。"),
            ("Nearing_2022", "38 个数据集上 DA 方法互不一致 → 本稿「三法同向、无一 FDR 显著」只能作弱正面证据的理由（§3.5、§4.6）。"),
            ("Zhou_2022", "LinDA 作为敏感性 DA 方法的出处（§2.3 方法清单、S-M.2.3）。"),
            ("McMurdie_2014", "稀释（rarefaction）不可取 → 本稿不做稀释、改用 CLR 与 prevalence 过滤的依据（§2.3）。"),
            ("Callahan_2016", "DADA2/ASV 级别的背景引用（§2.2 测序数据处理的一般性说明）。"),
        ],
    ),
    "02_permutation_and_multiplicity": (
        "Permutation p-values, resolution floors and multiple testing",
        "支撑 P1-M3（B≥m/α 预算、p 值不可能为 0、分辨率地板）、§2.4 家族式 FDR 与 §4.5 门控体系。"
        "本批新增的三条正是评审点名的必引：Phipson & Smyth 2010（p 值不可报 0，最小可达 1/(B+1)）、"
        "Knijnenburg 2009（置换次数与 p 值精度）、Benjamini & Hochberg 1995（BH 原始文献）。",
        [
            ("Phipson_2010_permutation", "评审 P1-M3 必引。§2.4 置换分辨率规则与 §4.5 门控体系的核心出处：置换 p 值下界是 1/(B+1)，任何实现都不得报 0。"),
            ("Knijnenburg_2009_permutations", "评审 P1-M3 必引。§2.4 中「B 的大小决定可达 p 的精度」这一论证的出处。"),
            ("Benjamini_1995_FDR", "评审 P1-M3 必引。§2.4 家族式 BH 校正的原始文献（216 个 primary 家族 + 40 个 domain 家族的口径都建立在它之上）。"),
        ],
    ),
    "03_functional_redundancy": (
        "Functional redundancy, diversity indices and the arithmetic-entanglement bound",
        "支撑 P2-M9（冗余指数与多样性指数的代数纠缠；构造性界 1 ≤ n_eff ≤ n_contrib；"
        "模拟族显示符号由算术生成）。稿件对应位置：§3.6（B19 构造性界 + 模拟族）、§4.3（"
        "「可证明而非仅观测」）、S-M S-A 段、Fig5-D 图注。",
        [
            ("Tian_2020", "人类肠道功能冗余的定量框架；n_eff / n_contrib 两个量的概念来源（§3.6 定义句）。"),
            ("Tian_2025_FR_hierarchy", "个体化冗余层级：冗余不是单一标量，支持本稿「单一样本级指数不足以表达冗余」的立场（§3.6、§4.3）。"),
            ("Louca_2016", "功能与分类解耦的经典证据；本稿「通路层面的富集不等于物种层面的富集」的依据（§4.3）。"),
            ("Louca_2018", "功能冗余的概念综述；§4.3 讨论冗余为何不能由分类多样性直接推断。"),
            ("Moya_2016", "扰动下冗余维持功能稳定；§4.3 讨论冗余的生物学意义（但不作为本稿观测相关系数的解释）。"),
            ("Eng_2018", "taxa–function 稳健性的定量处理；SES 零模型之外的另一条思路，列在 §4.3 的未来方向。"),
            ("Jost_2006", "熵与多样性的等价类；Shannon 指数在冗余指数中的角色（§3.6、B19 的多样性一侧）。"),
            ("Gut_2026_emergent_function", "「涌现功能而非微生物一致性」；支持本稿把冗余论证落在功能层、并明确放弃分类层推断（§4.3）。"),
        ],
    ),
    "04_plasmalogen_and_lipid_biology": (
        "Plasmalogens, ether lipids and the TG/HDL-C axis",
        "支撑主结果的生物学定位：醚脂（缩醛磷脂 + 烷基醚）与 HDL-C/TG 轴的关联、肝脏作为醚脂稳态器官、"
        "以及 LC-MS 定量与注释的方法学依据。稿件对应位置：§1 背景、§3.2、§4.1、§4.3、§4.6。",
        [
            ("Nishimukai_2007_plasmalogen_HDL", "人血清缩醛磷脂与 HDL 正相关、随年龄下降 —— 本稿「醚脂份额与 HDL-C 同向」的先验（§1、§4.1）。"),
            ("Adachi_2015_plasmalogen_CAD", "HDL 中的缩醛磷脂与冠心病相关；把醚脂-脂蛋白轴接到临床终点的桥梁（§1、§4.1）。"),
            ("Wang_2026_plasmalogen_liver", "肝脏醚脂稳态与胆固醇代谢的联系 —— 肝功能门控（AST/ALT）结果的可解释性来源（§3.3、§4.1、§4.3）。"),
            ("Mawatari_2017_plasmalogen_LCMS", "人血浆胆碱/乙醇胺缩醛磷脂分子种的准确定量方法；本稿 LC-MS 注释层级（B(ii)/B(iii)/D）讨论的参照（§2.2、§4.6 limitation 6）。"),
            ("Watanabe_2021_sharkliver_plasmalogen", "外源醚脂可提高内源缩醛磷脂并改善血脂标志物；支持「醚脂是可干预的生物学量」而非纯分析伪影（§4.3）。"),
            ("Dunn_2011", "血清/血浆大尺度代谢 profiling 的标准流程；§2.2 前处理与 QC（含 QC 注射与 CV 口径）的方法学依据。"),
            ("Pirillo_2021", "血脂异常全球流行病学；§1 开篇的疾病负担引用。"),
            ("Rinella_2023", "MASLD 新命名与共识；§4.3 讨论肝酶结果与脂肪性肝病时的术语依据。"),
            ("Eslam_2020", "MAFLD 定义；与 Rinella_2023 并列用于术语沿革（§4.3）。"),
        ],
    ),
    "05_microbiome_lipid_axis": (
        "Gut microbiome and lipid metabolism",
        "支撑 §1 的微生物组—血脂背景与 §4.1 的机制讨论；也是「功能层冗余」叙述的上游文献。",
        [
            ("Wang_2011", "肠道菌群代谢磷脂酰胆碱 → TMAO 与心血管风险；§1 微生物组影响宿主脂质代谢的经典起点。"),
            ("Pedersen_2016", "人肠道菌群影响宿主血清代谢组与胰岛素敏感性；§1、§4.1。"),
            ("Qin_2012", "2 型糖尿病肠道宏基因组关联研究；队列级宏基因组设计的参照（§1、§2.2）。"),
            ("Le_Chatelier_2013", "肠道微生物丰富度与代谢标志物的关联；本稿以 richness/MDE 讨论「无关联」的对照文献（§1、§4.4）。"),
            ("Fu_2015", "肠道微生物组解释血脂变异的可观比例；§1「微生物组—血脂」关联强度的定量依据（本批由 ``Fu_2015 via Le_Chatelier_2013`` 改为独立引用）。"),
            ("Jia_2017", "胆汁酸—菌群互作综述；§1 机制段落。"),
            ("Canfora_2015", "短链脂肪酸与体重/胰岛素敏感性；§1 机制段落。"),
            ("Li_2014", "胆汁酸信号与代谢疾病；§1 机制段落。"),
            ("Depommier_2019", "Akkermansia muciniphila 补充的人体干预；§1、§4.1 干预可能性。"),
            ("Plovier_2016", "Amuc_1100 蛋白的代谢效应；与 Depommier_2019 并列（§1）。"),
            ("Huang_2019", "普洱茶水提物经菌群改善高胆固醇；§1 饮食—菌群—血脂通路。"),
            ("Derrien_2017", "Akkermansia 的宿主功能综述；§1。"),
            ("Zhang_2025", "Akkermansia 缓解代谢紊乱的机制综述；§1。"),
            ("Kong_2025_gutmicrobiota_DL_review", "血脂异常管理中的肠道菌群综述；§1 与 §4.3 的落点文献。"),
            ("Guevara_Cruz_2019", "生活方式干预改善脂蛋白谱与代谢内毒素血症；§4.3 干预讨论。"),
            ("Zembron_Lacny_2021", "新蝶呤作为外周动脉疾病标志物；§4.6 讨论生物标志物时的旁证（非核心）。"),
        ],
    ),
    "06_dampness_syndrome_and_tcm": (
        "Dampness syndrome, CCMQ and the TCM context",
        "支撑湿证变量的定义、降级处理与可估性讨论（P3-M2、P3-M4）。稿件对应位置：§1、§2.1（湿证分层与 Shi 评分）、"
        "§3.4（湿证条件效应与 MDE）、§4.6 limitation 5。注意：本稿把湿证降级为设计分层/协变量，"
        "这些文献只支撑「变量如何定义」，不支撑「湿证与血脂存在关联」这一结论。",
        [
            ("Wang_2013_CCMQ", "CCMQ 体质量表的验证；Shi（湿）分量表的来源（§2.1）。"),
            ("Zhang_2023_CCMQ_short", "CCMQ 简版；§2.1 与 S-M.1.3 讨论条目级权重缺失时的替代依据。"),
            ("Luo_2024_HTG_dampness", "高甘油三酯血症与湿证、菌群的既有研究；§1 与 §4.4 的对照文献。"),
            ("Xu_2026_dampness_hyperuricemia", "湿证严重度与高尿酸血症；§3.7 尿酸探索层的临床背景。"),
            ("Wang_2025_dampness_preHTN", "高血压前期的肠道菌群与湿证；§1、§4.4。"),
            ("Wang_2026_dampness_COS", "中医湿证核心结局集；§4.6 讨论湿证测量标准化的落点文献。"),
            ("Chen_2026_pd_ML", "痰湿体质的可解释预测模型；§1 痰湿/湿证机器学习文献。"),
            ("Chen_2026_pd_dyslipidemia_metab", "痰湿型血脂异常的 LC-MS 代谢组学；§1、§4.4 的最近邻研究。"),
            ("Li_2023_Erchen_pd", "二陈汤改善痰湿型血脂异常氧化应激；§4.3 中医药干预讨论。"),
            ("Zhao_2026_earlyonset_DL", "早发血脂异常的患病率与危险因素；§1 与 §2.1 的流行病学背景（也是「青年队列」定位的支撑）。"),
            ("Liu_2025_dampheat_constipation", "儿童功能性便秘伴湿热证的菌群失调；§1 湿证—菌群的旁证（非核心）。"),
            ("Qiang_2026", "TyG 指数与痰湿体质；§1 与 §4.4 关于胰岛素抵抗代理指标的讨论。"),
            ("Han_2026", "针刺精准化中的痰湿证候候选修饰因子；§1 湿证研究现状的补充引用。"),
            ("Hu_2027", "肥胖痰湿体质的系统综述与 meta 分析；§1 湿证研究现状。"),
            ("Zhang_2026b", "湿热/寒湿腹泻大鼠模型的菌群差异；§1 湿证动物模型旁证。"),
            ("Sun_2026_CHD_pd_multiomics", "痰湿证冠心病患者的多组学（菌群 + 氨基酸/脂质代谢）；§1 与 §4.4 关于「湿证—代谢轴」的最近邻研究。"),
        ],
    ),
    "07_liver_enzymes_and_clinical": (
        "Liver enzymes, hepatic steatosis indices and clinical chemistry",
        "支撑 §3.3 肝功能门控（AST/ALT/AST-ALT 比）的临床解释与参考区间选择：为何用现行性别特异 ULN、"
        "为何 AST/ALT 比不是纤维化替代指标、以及肝酶与心血管风险的既有证据。",
        [
            ("Chen_2020_liverenzymes", "肝酶与心血管危险因素的关联；§3.3 结果解释。"),
            ("Kurdish_2021_liverenzymes", "肝酶与心血管代谢疾病的关联；§3.3。"),
            ("Ebrahimi_2021_fib4", "FIB-4/APRI/AST-ALT 比与 FibroScan 的比较；§3.3 与 §4.6 说明「AST/ALT 比不是纤维化诊断」的依据。"),
            ("Ebrahimi_2023_asthalt", "AST/ALT 比的诊断性能再评估；与 Ebrahimi_2021 并列（§3.3、§4.6）。"),
            ("Lin_2022_lipidlowering_MAFLD", "降脂治疗反应与 MAFLD 疗效；§4.3 用药方向的讨论（本稿无用药数据，仅作背景）。"),
        ],
    ),
    "08_statistics_and_ml": (
        "Statistics, resampling and machine learning",
        "支撑统计方法学：E-value 敏感性分析、倾向评分、嵌套交叉验证与选择偏倚、以及探索性 ML 方法。"
        "稿件对应位置：§2.3（E-value 与中介分析框架）、§2.4（PSM 敏感性分析）、§4.5（选择偏倚与嵌套 CV）、S-M。",
        [
            ("VanderWeele_2016", "中介分析实务指南；§2.3 中介/敏感性框架的方法学出处。"),
            ("VanderWeele_2017", "E-value 原始文献；§2.4 与 §3.3 的 E-value 口径声明（本批新增为独立引用）。"),
            ("Austin_2011", "倾向评分方法导论；§2.4 PSM 敏感性分析（33/44 配对）的方法学出处。"),
            ("Varma_2006", "交叉验证用于模型选择时的误差估计偏倚；§4.5 与 S-M §6.7（I-03 整改）的依据。"),
            ("Ambroise_2002", "特征选择后交叉验证的选择偏倚；与 Varma_2006 并列（§4.5）。"),
            ("Simon_2003", "微阵列数据用于诊断/预后时的陷阱；§4.5 三重引用之一。"),
            ("Collins_2015", "TRIPOD 报告规范；§4.5 与 S-M 的报告依据。"),
            ("Tingley_2014", "mediation R 包；§2.3 中介分析的实现层引用。"),
            ("Huang_2015", "高维中介效应假设检验；§2.3 方法边界的说明。"),
            ("Friedman_2010", "glmnet；§2.4 惩罚回归实现层引用。"),
            ("Kursa_2010", "Boruta 特征选择；§2.4 探索性特征选择的实现层引用。"),
            ("Breiman_2001", "随机森林；§2.4 探索性模型。"),
            ("Chen_2016", "XGBoost；§2.4 探索性模型。"),
            ("Lundberg_2017", "SHAP；§2.4 探索性模型的可解释性。"),
            ("Buuren_2011", "mice 多重插补；§2.1 明确「考虑过但未采用」的披露（本批新增引用）。"),
            ("Oksanen_vegan", "vegan 包（PERMANOVA/多样性）；§2.3 与 §3.5 的实现层引用。"),
            ("Ritchie_2015", "limma；§2.4 脂质组差异分析的实现层引用。"),
            ("Thevenot_2015", "ropls/PLS-DA；§2.4 与 §3.4 PLS-DA 实现层引用。"),
        ],
    ),
    "09_reporting_and_negative_results": (
        "Reporting guidelines, negative results and reproducibility",
        "支撑 STROBE/STORMS 清单、阴性结果的发表立场与可复现性叙述。"
        "稿件对应位置：§4.6、Declarations、两份 checklist、S-M.5（可复现性体系）。",
        [
            ("Mirzayi_2021", "STORMS 清单（Nat Med 2021）；checklist_storms.md 的规范来源。"),
            ("Vandenbroucke_2014", "STROBE 解释与详述版（E&E）；checklist_strobe.md 的规范来源。"),
            ("Nasser_2024_negative", "发表阴性结果对科学的价值；§4.6 与 §4.2 阴性结果立场的引用。"),
            ("Blanco_M_guez_2023", "MetaPhlAn 4；§2.2 物种层注释的实现层引用。"),
            ("Beghini_2021", "HUMAnN 3；§2.2 通路层的实现层引用。"),
            ("Tian_2025_GutMetaNet", "肠道水平基因转移数据库；§4.3 讨论功能冗余的旁证（非核心）。"),
            ("Fassarella_2020", "肠道菌群稳定性与韧性综述；§4.3。"),
        ],
    ),
}

HEADER = """# {title}

> 本文件由 `src/review/rb_b18c_build_notes.py` 依据 `docs/references.bib`
> 与 `outputs/05_review_response/B18b_pmid_lookup.tsv`（Europe PMC DOI 查号）生成——
> **不要手改**：改 bib 或重跑查号脚本后重跑生成器即可。每条给出 PMID/PMCID/OA 状态，
> 以及它在本稿中支撑哪一条修改。生成时间见 git 提交。

{lead}

共 {n} 条。
"""

ENTRY = """### {key}

- **{title}**
- {journal} {year}　PMID: {pmid}　PMCID: {pmcid}　OA: {oa}
- DOI: `{doi}`
- **本稿用途**：{use}
"""


def main() -> int:
    bib = R.parse_bib((P.DOCS_DIR / "references.bib").read_text(encoding="utf-8"))
    # The identifier table lives in the (git-ignored) outputs layer. Regenerate it first with
    # rb_b18b_pmid_lookup.py; when it is absent the notes are still produced, with the
    # identifier columns blank, so the committed notes can always be reproduced.
    if IDS.exists():
        ids = pd.read_csv(IDS, sep="\t", dtype=str).fillna("")
        ids["pmid"] = ids["pmid"].str.replace(r"\.0$", "", regex=True)
        idmap = {r.key: r for r in ids.itertuples()}
    else:
        print(f"  .. identifier table absent ({IDS}); rerun rb_b18b_pmid_lookup.py for PMIDs", file=sys.stderr)
        idmap = {}

    NOTES.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    index_rows = []
    for fname, (title, lead, items) in THEMES.items():
        blocks = []
        for key, use in items:
            f = bib.get(key)
            if f is None:
                print(f"  !! missing in bib: {key}", file=sys.stderr)
                continue
            r = idmap.get(key)
            blocks.append(
                ENTRY.format(
                    key=key,
                    title=R._clean(f.get("title", "")),
                    journal=R._clean(f.get("journal") or f.get("booktitle") or ""),
                    year=R._clean(f.get("year", "")),
                    pmid=(r.pmid if r is not None else "") or "—",
                    pmcid=(r.pmcid if r is not None else "") or "—",
                    oa=(r.is_open_access if r is not None else "") or "—",
                    doi=R._clean(f.get("doi", "")) or "—",
                    use=use,
                )
            )
            seen.add(key)
        path = NOTES / f"{fname}.md"
        path.write_text(
            HEADER.format(title=title, lead=lead, n=len(blocks)) + "\n" + "\n".join(blocks),
            encoding="utf-8",
        )
        index_rows.append((fname, title, len(blocks)))
        print(f"wrote {path.name}: {len(blocks)} entries")

    unused = sorted(set(bib) - seen)
    idx = [
        "# 92_references/notes — 主题索引",
        "",
        "按主题的文献要点。每个文件由生成器写出（见各文件抬头），本索引亦同。",
        "",
        "| 主题文件 | 覆盖内容 | 条目数 |",
        "|---|---|---|",
    ]
    for fname, title, n in index_rows:
        idx.append(f"| `{fname}.md` | {title} | {n} |")
    idx += [
        "",
        f"合计覆盖 **{len(seen)}** 条（`docs/references.bib` 共 {len(bib)} 条）。",
        "",
        f"未被主题收录的 {len(unused)} 条（bib 保留但本稿未引用或仅作储备）：",
        "",
    ]
    idx += [f"- `{k}`" for k in unused]
    (NOTES / "README.md").write_text("\n".join(idx) + "\n", encoding="utf-8")
    print(f"wrote notes/README.md: {len(seen)} covered, {len(unused)} not themed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
