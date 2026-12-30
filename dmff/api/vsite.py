import openmm.app as app
from typing import List, Union, Tuple

# Trainable values of a site: name in paramset["VirtualSite"] -> position in
# VirtualSite.weights. The weight of the first atom is 1 minus the others.
VSITE_PARAMS = {
    "average2": {"vsite_w2_type_2": 1},
    "average3": {"vsite_w2_type_3": 1, "vsite_w3_type_3": 2},
    "2fd": {"vsite_dist_type_2fd": 0},
    "3fd": {"vsite_dist_type_3fd": 0},
}


def readWeights(attrib) -> List[float]:
    """The values weight1, weight2, ... of a virtual-site definition."""
    weights = []
    while f"weight{len(weights) + 1}" in attrib:
        weights.append(float(attrib[f"weight{len(weights) + 1}"]))
    return weights


def readSmartsNode(attrib) -> Tuple[str, List[float]]:
    """Type and weights of a <VirtualSite smarts=...> node of a NonbondedForce."""
    vtype = {1: "2fd", 2: "3fd", 3: "average2", 4: "average3"}.get(
        int(attrib.get("vtype", "1")), "2fd")
    if vtype in ("2fd", "3fd"):
        return vtype, [float(attrib.get("distance", "0.0"))]
    return vtype, readWeights(attrib)


def numberVSiteDefinitions(ffinfo):
    """
    Number the virtual-site definitions of a force field.

    Definitions are counted per type in the order of the XML: those of the
    residues, then the SMARTSVSiteOperator, then the NonbondedForce nodes. The
    numbers depend on the force field alone, so every topology, and whoever
    writes the values back into the XML, reads paramset["VirtualSite"] alike.

    Returns
    -------
    number : dict
        (section, ...) -> number of the definition among those of its type.
        Keys are ("Residues", residue, site), ("Operators", node) and
        ("NonbondedForce", node), by position in ``ffinfo``.
    weights : dict
        type -> weights of its definitions, in that order.
    """
    found = []
    for i, residue in enumerate(ffinfo["Residues"]):
        for j, site in enumerate(residue["vsites"]):
            found.append((("Residues", i, j), site["type"], readWeights(site)))
    for i, node in enumerate(ffinfo["Operators"].get("SMARTSVSiteOperator", [])):
        found.append((("Operators", i), node["attrib"]["vtype"], readWeights(node["attrib"])))
    for i, node in enumerate(ffinfo["Forces"].get("NonbondedForce", {"node": []})["node"]):
        if node["name"] == "VirtualSite":
            found.append((("NonbondedForce", i), *readSmartsNode(node["attrib"])))

    number, weights = {}, {}
    for key, vtype, values in found:
        if vtype in VSITE_PARAMS:
            number[key] = len(weights.setdefault(vtype, []))
            weights[vtype].append(values)
    return number, weights


class VirtualSite:

    def __init__(self, vtype, atoms, weights, vatom=None, meta={}):
        # https://manual.gromacs.org/documentation/2019-rc1/reference-manual/functions/interaction-methods.html#virtualsites
        # vtype: 2, 2fd, 3, 3fd, 3fad, 3out, 4fdn
        # only support 2, 3, 2fd, 3fd for now
        self.type = vtype 
        self.atoms = atoms
        self.weights = weights
        self.vatom = vatom
        # meta["vsidx"]: number of the definition, see numberVSiteDefinitions
        self.meta = meta

    def __deepcopy__(self, memo):
        return VirtualSite(self.type, self.atoms, self.weights, vatom=self.vatom, meta=self.meta)

    def __repr__(self):
        s = f"Virtual site type: {self.type} with \natoms: "
        for atom in self.atoms:
            s += f"{atom} "
        s += f"\nweights: "
        for weight in self.weights:
            s += f"{weight} "
        return s