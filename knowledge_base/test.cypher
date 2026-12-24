CREATE(p:Patient{id:"1",name:"HEHE"})
CREATE(d:diabetes{name:"Type 2 diabetes"})
CREATE(p)-[HAS_DIABETES]->(d)



MATCH(p:Patient)-[HAS_DIABETES]->(d:diabetes)
WHERE p.id = 1
RETURN p.id , d.name