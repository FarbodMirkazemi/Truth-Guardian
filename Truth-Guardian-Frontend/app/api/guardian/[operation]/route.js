import { proxy } from '../../../../lib/proxy.mjs';
export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';
export async function GET(request, { params }) { return proxy(request, (await params).operation); }
export async function POST(request, { params }) { return proxy(request, (await params).operation); }
