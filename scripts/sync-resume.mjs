import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const webAppRoot = path.resolve(__dirname, '..');

const candidatePaths = [
    path.resolve(webAppRoot, '..', '..', 'Resume', 'Resume_Context.MD'),
    path.resolve(webAppRoot, '..', 'Resume', 'RESUME_CONTEXT.md'),
];

const resumeContextPath = candidatePaths.find(p => fs.existsSync(p));

console.log('--- Checking Resume & Project Context Sync ---');
if (resumeContextPath) {
    console.log('Found source of truth: ' + resumeContextPath);
    const content = fs.readFileSync(resumeContextPath, 'utf-8');

    const hasLatestCGPA = content.includes('8.93');
    const hasTop150 = content.includes('Top 150');
    const flagshipProjects = [
        'Bolo Hisaab',
        'OmniSync',
        'StreamFlow',
        'SyncDocs',
        'Depthwise',
        'RiskShield',
        'Kestrel',
        'Pitwall',
        'FinFlow',
    ];
    const missingProjects = flagshipProjects.filter(
        name => !content.toLowerCase().includes(name.toLowerCase())
    );

    console.log('- Latest CGPA (8.93) in sync: ' + (hasLatestCGPA ? 'YES' : 'NO'));
    console.log('- Top 150 HackerRank award in sync: ' + (hasTop150 ? 'YES' : 'NO'));
    console.log(
        '- Flagship Projects in sync: ' +
            (missingProjects.length === 0 ? 'YES' : `NO (missing: ${missingProjects.join(', ')})`)
    );
} else {
    console.log('Resume_Context.MD not found at parent workspace path. Using local src/data/ snapshots.');
}

console.log('Data synchronization check complete.');
