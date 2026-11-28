# Representative structural constraint

The complete evaluated constraint set is not included. This rule shows how the parser and validator consume a public SHACL-style declaration.

# SHACL-WL-001: A well has a section [EVD-PUBLIC]
dro:WellShape a sh:NodeShape ;
    sh:targetClass dro:Well ;
    sh:property [
        sh:path dro:hasSection ;
        sh:minCount 1 ;
    ] .
