from Bio.PDB import PDBParser, PDBIO, Select
from Bio.PDB.PDBExceptions import PDBConstructionWarning
import warnings

# 忽略警告
warnings.simplefilter('ignore', PDBConstructionWarning)

# --- 配置区 ---
# 这是我们之前用 define_pockets.py 计算出的精确结果
POCKET_DEFINITIONS = {
    "IL23R_pocket": {
        "source_pdb": "../RFdiffusion/target/AF-Q5VWK5-IL23R.pdb",
        "source_chain": "A",
        "residue_ids": [24,25,26,27,28,29,30,31,56,57,58,62,67,70,98,99,100,102,105,106,107,108,109,110,111,112,113,115,116,117,118],
        "output_pdb": "data/IL23R_pocket_final.pdb"
    },
    "TNFR1_pocket": {
        "source_pdb": "../RFdiffusion/target/AF-P19438-TNFAR.pdb",
        "source_chain": "A",
        # 我们使用之前选出的最大的E链口袋
        "residue_ids": [23,32,38,40,57,58,59,60,61,62,63,64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,107,108,109,110,111,113,115,202,210,304,307,312,315,321,322,326,331,332,334,336,339,341,345,347],
        "output_pdb": "data/TNFR1_pocket_final.pdb"
    }
}

# --- 定义一个标准的 ResidueSelector 类 ---
class ResidueSelector(Select):
    def __init__(self, chain_id, residue_ids):
        self.chain_id = chain_id
        self.residue_ids = set(residue_ids)

    def accept_model(self, model):
        return 1

    def accept_chain(self, chain):
        return 1 if chain.get_id() == self.chain_id else 0

    def accept_residue(self, residue):
        # 只接受在列表中的残基
        return 1 if residue.get_id()[1] in self.residue_ids else 0

# --- 主程序 ---
parser = PDBParser()
io = PDBIO()

print("正在使用自定义脚本创建口袋文件...")
for pocket_name, config in POCKET_DEFINITIONS.items():
    print(f"  - 正在创建 {pocket_name}...")
    try:
        structure = parser.get_structure("source", config["source_pdb"])
        io.set_structure(structure)
        
        selector = ResidueSelector(config["source_chain"], config["residue_ids"])
        io.save(config["output_pdb"], selector)
        
        print(f"    ✅ 已将 {len(config['residue_ids'])} 个残基保存到 {config['output_pdb']}")
    except Exception as e:
        print(f"    ❌ 创建口袋时发生错误: {e}")

print("口袋文件创建完成！")
