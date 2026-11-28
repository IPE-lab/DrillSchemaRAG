# Representative relations from Fig. 1

| URI | Name | Domain | Range | Cardinality | Inverse | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| dro:hasSection | 包含井段 | dro:Well | dro:WellSection | - | - | EVD-PUBLIC |
| dro:hasFormation | 钻遇地层 | dro:WellSection | dro:Formation | - | - | EVD-PUBLIC |
| dro:hasCasing | 包含套管 | dro:WellSection | dro:Casing | - | - | EVD-PUBLIC |
| dro:usesDrillingFluid | 使用钻井液 | dro:WellSection | dro:DrillingFluid | - | - | EVD-PUBLIC |
| dro:hasDrillString | 使用钻具组合 | dro:WellSection | dro:DrillString | - | - | EVD-PUBLIC |
| dro:hasDrillBit | 使用钻头 | dro:WellSection | dro:DrillBit | - | - | EVD-PUBLIC |
| dro:hasOperation | 包含作业 | dro:WellSection | dro:Operation | - | - | EVD-PUBLIC |
| dro:hasStage | 具有阶段 | dro:Operation | dro:OperationStage | - | - | EVD-PUBLIC |
| dro:hasRisk | 存在风险 | dro:Operation | dro:Risk | - | - | EVD-PUBLIC |
| dro:hasMitigation | 具有缓解措施 | dro:Risk | dro:SafetyMeasure | - | - | EVD-PUBLIC |
| dro:hasEmergencyProcedure | 具有应急程序 | dro:Risk | dro:EmergencyProcedure | - | - | EVD-PUBLIC |
| dro:hasConstraint | 具有约束 | dro:Operation | dro:Constraint | - | - | EVD-PUBLIC |
| dro:hasQualityRequirement | 具有质量要求 | dro:Operation | dro:QualityRequirement | - | - | EVD-PUBLIC |
