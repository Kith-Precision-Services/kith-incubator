// SPDX-License-Identifier: Apache-2.0

// One workgroup-wide sum: a subgroup add, then a pass over the subgroups' parts.
shared float s_part[256];
float wg_sum(float v) {
    const float s = subgroupAdd(v);
    if (subgroupElect()) s_part[gl_SubgroupID] = s;
    barrier();
    float t = 0.0;
    for (uint i = 0u; i < gl_NumSubgroups; ++i) t += s_part[i];
    barrier();
    return t;
}
