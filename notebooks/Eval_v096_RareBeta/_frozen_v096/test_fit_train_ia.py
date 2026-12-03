"""Small train-only IA regression: multi-parent conjunction, off-axis parents and aliases."""
import csv
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from core import fit_train_ia as ia


class TestFittedIA(unittest.TestCase):
    def test_unavailable_mapping_reasons(self):
        from core.weighted.propagation import Term
        active="GO:0000001"
        obsolete="GO:0000002"
        different="GO:0000003"
        new="GO:0000004"
        other_task="GO:0000005"
        absent="GO:0000006"
        records={active:Term(id=active,namespace="biological_process"),
                 obsolete:Term(id=obsolete,namespace="biological_process",obsolete=True,replacements=[active]),
                 different:Term(id=different,namespace="biological_process"),
                 other_task:Term(id=other_task,namespace="cellular_component")}
        _, reasons, targets=ia.registry_targets(
            [obsolete,obsolete,new,different,absent,other_task],[active,obsolete,active,active,absent,other_task],
            {active:0,different:1},records,{},"bp")
        self.assertEqual(list(targets),[0,-1,-1,-1,-1,-1])
        self.assertEqual(reasons,[None,"obsolete_without_active_frozen_mapping","raw_id_absent_from_obo",
                                  "registry_obo_mapping_conflict","absent_from_obo","wrong_namespace"])

    def test_native_frozen_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            root="GO:0008150"
            a,b,c,x,y,alt,off,never,orphan,cross=[f"GO:{j:07d}" for j in range(1,11)]
            def term(g, parents=(), *, alias=None, namespace="biological_process"):
                return ("[Term]\nid: "+g+"\nnamespace: "+namespace+"\n"
                        +("alt_id: "+alias+"\n" if alias else "")
                        +"".join(s+"\n" for s in parents)+"\n")
            obo=d/"frozen.obo"
            obo.write_text(term(root)+term(a,["is_a: "+root])+term(b,["is_a: "+root])
                    +term(c,["is_a: "+a,"relationship: part_of "+b,"relationship: part_of "+cross,"relationship: part_of BFO:9999999"],alias=alt)
                    +term(x,["is_a: "+a])+term(y,["is_a: "+b])+term(off,["is_a: "+a])
                    +term(never,["is_a: "+off])+term(orphan)+term(cross,namespace="cellular_component"))
            raw=[root,alt,c,x,y,never,orphan]
            canonical=[root,c,c,x,y,never,orphan]
            reg=d/"go_registry.tsv"
            reg.write_text("go_idx\tinput_go_id\tgo_id\n"+"".join(f"{i}\t{g}\t{h}\n" for i,(g,h) in enumerate(zip(raw,canonical))))
            (d/"gg_relations_manifest.json").write_text(json.dumps(dict(task="bp",num_go_terms=len(raw),
                input_go_ids_sha256=ia.ordered_sha(raw),go_ids_sha256=ia.ordered_sha(canonical),
                ontology_source=str(obo),ontology_sha256=ia.sha(obo))))
            proteins=d/"protein_registry.csv"
            proteins.write_text("protein_idx,protein_id,role,dataset_mode\n"+"".join(
                f"{i},p{i},{'weak' if i==5 else 'core'},{'weak' if i==5 else 'train'}\n" for i in range(6)))
            # Four train proteins, followed by held-out and weak examples whose c annotations must not enter counts.
            gold=[[1,2],[3,4],[3],[4],[2],[2]]
            np.save(d/"ptr.npy",np.r_[0,np.cumsum([len(row) for row in gold])])
            np.save(d/"idx.npy",np.asarray(np.concatenate(gold),dtype=np.int32))
            coo_file=d/"gold_protein_go_edge_index.i32.npy"
            np.save(coo_file,np.asarray([(i,g) for i,gs in enumerate(gold) for g in gs],np.int32).T)
            inv=d/"index.json"
            inv.write_text(json.dumps({"indices":{"gold":{"source_edge_index":str(coo_file)}}}))
            files={}
            hashes={}
            for key, arr in [('training_core_ids',[0,1,2,3]),('validation_ids',[4]),('training_weak_ids',[5]),
                             ('core_counts',[0,1,1,2,2,0,0]),('seen_task_mask',np.ones(7,bool))]:
                name=key+".npy"
                np.save(d/name,arr); files[key]=name;hashes[name]=ia.sha(d/name)
            src={'inverted_manifest':inv,'gold_indptr':d/"ptr.npy",'gold_go_idx':d/"idx.npy",'task_registry':reg,'protein_registry':proteins}
            manifest=d/"native.json"
            manifest.write_text(json.dumps(dict(schema="nbs-weak-dataset-v094-r1",task="bp",complete=True,
                num_registry_proteins=6,num_training_core_proteins=4,num_validation_proteins=1,num_training_weak_proteins=1,
                num_task_go=len(raw),files=files,hashes=hashes,sources={k:dict(path=str(v),sha256=ia.sha(v)) for k,v in src.items()})))
            with patch.dict(ia.FROZEN,{"bp":("fixture",ia.sha(manifest))}):
                args=["--task","bp","--manifest",str(manifest)]
                ia.main(args+["--out-dir",str(d/"out")])
                with (d/"out/ia_audit.tsv").open() as f:
                    rows={r["go_id"]:r for r in csv.DictReader(f,delimiter="\t")}
                with (d/"out/manifest.json").open() as f:
                    self.assertEqual(json.load(f)["n_cross_namespace_edges_excluded"],2)
                # A,B have 3 members each, their conjunction has 2; 1 protein annotated c or its alias.
                self.assertEqual(rows[c]["all_direct_parents_core_count"],"2")
                self.assertEqual(rows[c]["n_direct_parents"],"2")
                self.assertAlmostEqual(float(rows[c]["ia_bits"]),math.log2(3/2))
                self.assertEqual(rows[alt]["ia_bits"],rows[c]["ia_bits"])
                self.assertEqual(rows[never]["status"],"unobserved_parent_context")
                self.assertEqual(float(rows[root]["ia_bits"]),0.)
                self.assertEqual(rows[orphan]["ia_bits"],"NA")
                supplement=d/"extra.tsv"
                supplement.write_text("protein_id\tgo_id\np0\t"+off+"\n")
                ia.main(args+["--out-dir",str(d/"extra_out"),"--extra-train-annotations",str(supplement)])
                with (d/"extra_out/ia_audit.tsv").open() as f:
                    er={r["go_id"]:r for r in csv.DictReader(f,delimiter="\t")}
                self.assertEqual(float(er[never]["ia_bits"]),1.)
                supplement.write_text("protein_id\tgo_id\np4\t"+off+"\n")
                with self.assertRaisesRegex(ValueError,"training-core"):
                    ia.main(args+["--out-dir",str(d/"invalid"),"--extra-train-annotations",str(supplement)])
                self.assertFalse((d/"invalid").exists())
                # Prefer an exact digest on either mount, even with a mismatched copy at the first path.
                mp=d/"project/outputs/latence_nbs_experiments/fixture/unified_dataset_manifest.json"
                dp=d/"data/outputs/latence_nbs_experiments/fixture/unified_dataset_manifest.json"
                for f,text in ((mp,manifest.read_text()),(dp,"{}")):
                    f.parent.mkdir(parents=True,exist_ok=True)
                    f.write_text(text)
                for name in files.values():
                    (mp.parent/name).write_bytes((d/name).read_bytes())
                file=ia.fit_for_task("bp",d/"out",d/"project",d/"data")
                self.assertEqual(file,d/"out/ia.tsv")
                (d/"idx.npy").unlink()
                recovered=ia.fit_for_task("bp",d/"recovered",d/"project",d/"data")
                self.assertEqual(file.read_bytes(),recovered.read_bytes())
                recovered_inputs=json.loads((d/"recovered/manifest.json").read_text())["source_files"]
                self.assertEqual(recovered_inputs["gold_go_idx"]["reconstructed_from"],"original_gold_coo")
                self.assertEqual(ia.fit_for_task("bp",d/"out",d/"project",d/"data"),file)
                edge=np.load(coo_file)
                edge[1,0]=0
                np.save(coo_file,edge)
                with self.assertRaisesRegex(ValueError,"archived CSR SHA-256"):
                    ia.fit_for_task("bp",d/"wrong_gold",d/"project",d/"data")



if __name__=="__main__":
    unittest.main()
