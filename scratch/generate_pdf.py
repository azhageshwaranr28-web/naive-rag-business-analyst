from fpdf import FPDF

class PDF(FPDF):
    def header(self):
        self.set_font('helvetica', 'B', 15)
        self.cell(190, 10, 'ACME Corp Annual Financial Report 2026', border=False, align='C')
        self.ln(10)

    def footer(self):
        self.set_y(-15)
        self.set_font('helvetica', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()}/{{nb}}', align='C')

pdf = PDF()
pdf.alias_nb_pages()
pdf.add_page()
pdf.set_font('helvetica', '', 12)

# Page 1: Executive Summary
pdf.cell(190, 10, 'Executive Summary')
pdf.ln(10)
pdf.multi_cell(190, 10, 'This report outlines the financial performance of ACME Corp for the fiscal year 2026. Despite a challenging macroeconomic environment, the company achieved record revenue growth and expanded its operating margins.')
pdf.multi_cell(190, 10, 'Key Highlights:\n- Total Revenue: $1.2 Billion (Up 15% YoY)\n- Net Income: $250 Million\n- New Market Expansions: APAC region launched successfully.')

pdf.add_page()
# Page 2: Financial Operations
pdf.cell(190, 10, 'Financial Operations & Market Analysis')
pdf.ln(10)
pdf.multi_cell(190, 10, 'The core operations demonstrated high resilience. The software services segment grew by 22%, driven by the launch of the new AI RAG platform. Hardware sales remained flat but profitable.')
pdf.multi_cell(190, 10, 'Operational expenses were reduced by 5% through the implementation of automated processes across the supply chain. Marketing spend was optimized, yielding a 30% higher ROI.')

pdf.add_page()
# Page 3: Future Outlook
pdf.cell(190, 10, '2027 Outlook & Strategic Goals')
pdf.ln(10)
pdf.multi_cell(190, 10, 'Looking ahead to 2027, ACME Corp expects to maintain a growth rate of 10-12%. Strategic priorities include scaling the new data intelligence platform and acquiring synergistic startups in the cybersecurity sector.')
pdf.multi_cell(190, 10, 'We remain committed to delivering exceptional value to our shareholders and maintaining our strong balance sheet. The executive board is confident in the 5-year roadmap.')

pdf.output('v:/P1-Naive RAG/naive-rag-business-analyst/data/documents/annual_report.pdf')
print("annual_report.pdf created.")
