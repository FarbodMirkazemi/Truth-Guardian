"""Preserve native OMML while giving equation numbers valid Word layout cells."""
from pathlib import Path
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.enum.text import WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
def finalize(path):
 d=Document(path)
 for style in [d.styles['Title'],d.styles['Caption']]:
  for node in style.element.xpath('./w:pPr/w:pBdr'):node.getparent().remove(node)
 cap=d.styles['Caption'];cap.font.name='Times New Roman';cap.font.size=Pt(9.5);cap.font.bold=False;cap.font.italic=False;cap.font.color.rgb=RGBColor.from_string('241A30')
 for p in d.paragraphs:
  if p.style.name=='Title':
   for node in p._p.xpath('./w:pPr/w:pBdr'):node.getparent().remove(node)
  if p.style.name=='Caption':
   for r in p.runs:r.font.color.rgb=RGBColor.from_string('241A30');r.font.size=Pt(9.5)
 for sec in d.sections:
  sec.different_first_page_header_footer=True
  h=sec.header.paragraphs[0];h.text='Truth Guardian\tWP5.1 and WP5.2';h.paragraph_format.tab_stops.add_tab_stop(Inches(6.53),WD_TAB_ALIGNMENT.RIGHT)
 # Do not recreate equation tables on repeated executions.
 existing=len(d._element.xpath('.//w:tblCaption[starts-with(@w:val,"Equation ")]'))
 if not existing:
  paras=[p for p in d.paragraphs if p._p.xpath('./m:oMathPara')]
  for n,p in enumerate(paras,1):
   table=d.add_table(rows=1,cols=2);table.autofit=False;table.columns[0].width=Inches(6.0);table.columns[1].width=Inches(.45);table.cell(0,0).width=Inches(6.0);table.cell(0,1).width=Inches(.45)
   pr=table._tbl.tblPr;caption=OxmlElement('w:tblCaption');caption.set(qn('w:val'),'Equation '+str(n));pr.append(caption)
   borders=OxmlElement('w:tblBorders')
   for edge in ['top','left','bottom','right','insideH','insideV']:
    el=OxmlElement('w:'+edge);el.set(qn('w:val'),'nil');borders.append(el)
   pr.append(borders);margins=OxmlElement('w:tblCellMar')
   for edge in ['top','left','bottom','right']:
    el=OxmlElement('w:'+edge);el.set(qn('w:w'),'0');el.set(qn('w:type'),'dxa');margins.append(el)
   pr.append(margins);cant=OxmlElement('w:cantSplit');table.rows[0]._tr.get_or_add_trPr().append(cant)
   dest=table.cell(0,0).paragraphs[0];dest.paragraph_format.space_before=Pt(4);dest.paragraph_format.space_after=Pt(6)
   dest._p.append(p._p.xpath('./m:oMathPara')[0]);num=table.cell(0,1).paragraphs[0];num.alignment=2;num.paragraph_format.space_before=Pt(4);num.paragraph_format.space_after=Pt(6);num.add_run('('+str(n)+')').font.size=Pt(10)
   p._p.addnext(table._tbl);p._p.getparent().remove(p._p)
 d.save(path)
if __name__=='__main__':
 root=Path.cwd()/'wp5_1_2'
 for rel in ['report/Truth_Guardian_Scientific_Report.docx','supplementary/Truth_Guardian_Supplementary_Material.docx']:finalize(root/rel)
