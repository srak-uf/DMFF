from ..utils import DMFFException
from .base import BaseOperator
from ..api.xmlio import XMLIO
from ..api.vsite import VirtualSite, numberVSiteDefinitions
from ..api.vstools import insertVirtualSites
from ..api.topology import DMFFTopology
from ..api.graph import matchTemplate
from typing import List, Union
import openmm.app as app
import networkx as nx


class TemplateVSiteOperator(BaseOperator):

    def __init__(self, ffinfo):
        self.atype_to_elem = {}
        for atype in ffinfo["AtomTypes"]:
            atype, elem = atype["name"], atype["element"]
            self.atype_to_elem[atype] = elem

        self.residue_templates = []
        self.residue_infos = []
        # vsidx of the sites of each entry of residue_infos
        self.vsite_numbers = []
        number, _ = numberVSiteDefinitions(ffinfo)
        for nres, residue in enumerate(ffinfo["Residues"]):
            if len(residue["vsites"]) > 0:
                self.residue_infos.append(residue)
                self.vsite_numbers.append(
                    [number.get(("Residues", nres, i)) for i in range(len(residue["vsites"]))])
                self.residue_templates.append(self.template2graph(residue))

    def template2graph(self, template):
        graph = nx.Graph()
        name2idx = {}
        for na, atom in enumerate(template["particles"]):
            name = atom["name"]
            atype = atom["type"]
            elem = self.atype_to_elem[atype]
            if elem is None or elem == "EP":
                continue
            name2idx[name] = na
            external_bond = name in template["externals"]
            graph.add_node(atom["name"], element=elem,
                           external_bond=external_bond, **atom)
        for bond in template["bonds"]:
            a1, a2 = bond["atomName1"], bond["atomName2"]
            graph.add_edge(a1, a2)
        return graph

    def res2graph(self, topdata, residx):
        atoms = [a for a in topdata.atoms()]
        residue = [r for r in topdata.residues()][residx]
        residue_indices = [a.index for a in residue.atoms()]
        graph = nx.Graph()
        # add nodes
        for atom in residue_indices:
            external_bond = False
            bonded_atoms = topdata._bondedAtom[atom]
            for bonded in bonded_atoms:
                if bonded not in residue_indices:
                    external_bond = True
            if isinstance(atoms[atom].element, str):
                elem = atoms[atom].element
            elif isinstance(atoms[atom].element, app.element.Element):
                elem = atoms[atom].element.symbol
            elif atoms[atom].element is None:
                continue
            graph.add_node(
                atom, name=atoms[atom].name, element=elem, external_bond=external_bond)
            for bonded in bonded_atoms:
                if bonded < atom and bonded in residue_indices:
                    graph.add_edge(atom, bonded)
        return graph

    def operate(self, topdata: DMFFTopology, **kwargs) -> DMFFTopology:
        # get vslist
        vslist = []
        atoms = [a for a in topdata.atoms()]
        for atom in atoms:
            atom.meta.pop("template_name", None)
        for residue in topdata.residues():
            rgraph = self.res2graph(topdata, residue.index)
            for nt, tgraph in enumerate(self.residue_templates):
                is_matched, matched_dict, atype_dict = matchTemplate(
                    rgraph, tgraph)
                if is_matched:
                    name2idx_template = {}
                    for k, v in matched_dict.items():
                        name2idx_template[v] = k
                        # In a symmetric molecule several matches are possible.
                        # TemplateATypeOperator has to use this one, or a site
                        # gets the charge of another definition.
                        atoms[k].meta["template_name"] = v
                    for vs, vsidx in zip(self.residue_infos[nt]["vsites"], self.vsite_numbers[nt]):
                        vtype = vs["type"]
                        meta = {"vsidx": vsidx, "template_name": str(vs["siteName"])}
                        if vtype == "average2":
                            a1_name, a2_name = str(vs["atomName1"]), str(vs["atomName2"])
                            vs_name = vs["siteName"]
                            a1_idx = name2idx_template[a1_name]
                            a2_idx = name2idx_template[a2_name]
                            a1, a2 = atoms[a1_idx], atoms[a2_idx]
                            # vs["weight1"]がstrのとき,floatに変換
                            if isinstance(vs["weight1"], str):
                                vs["weight1"] = float(vs["weight1"])
                            if isinstance(vs["weight2"], str):
                                vs["weight2"] = float(vs["weight2"])
                            w1, w2 = vs["weight1"], vs["weight2"]
                            vsite = VirtualSite(vtype, [a1, a2], [w1, w2], meta=meta)
                            vslist.append(vsite)
                        elif vtype == "average3":
                            a1_name, a2_name, a3_name = str(vs["atomName1"]), str(vs["atomName2"]), str(vs["atomName3"])
                            vs_name = vs["siteName"]
                            a1_idx = name2idx_template[a1_name]
                            a2_idx = name2idx_template[a2_name]
                            a3_idx = name2idx_template[a3_name]
                            a1, a2, a3 = atoms[a1_idx], atoms[a2_idx], atoms[a3_idx]
                            w1, w2, w3 = float(vs["weight1"]), float(vs["weight2"]), float(vs["weight3"])
                            vsite = VirtualSite(vtype, [a1, a2, a3], [w1, w2, w3], meta=meta)
                            vslist.append(vsite)
                    break
        self.vslist = vslist
        return insertVirtualSites(topdata, vslist)
