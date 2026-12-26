#!/usr/bin/env node
/**
 * Provision an AWS EC2 Windows Server 2022 + NVIDIA A10G (24 GB Ampere) VM
 * (g5.2xlarge: 8 vCPU, 32 GB RAM, 1x NVIDIA A10G 24 GB — closest cloud match
 * to HP Z4 G4 + RTX A5000 24 GB) using pure Node.js (zero npm dependencies).
 *
 * Auth env vars:
 *   AWS_ACCESS_KEY_ID
 *   AWS_SECRET_ACCESS_KEY
 *   AWS_SESSION_TOKEN        (optional, for STS temporary credentials)
 *
 * Usage:
 *   node scripts/provision-aws-win-gpu.mjs --region eu-central-1 --spot
 *   node scripts/provision-aws-win-gpu.mjs --region eu-central-1 --on-demand
 *   node scripts/provision-aws-win-gpu.mjs --region eu-central-1 --terminate i-0123456789abcdef0
 */

import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';

function parseArgs(argv) {
  const opts = {
    region: process.env.AWS_DEFAULT_REGION || process.env.AWS_REGION || 'eu-central-1',
    instanceType: 'g5.2xlarge',
    volumeGb: 120,
    spot: true,
    name: 'aristo-win-gpu-test',
    rdpCidr: '0.0.0.0/0',
    keyName: '',
    terminate: '',
    dryRun: false,
  };
  for (let i = 2; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--region') opts.region = argv[++i];
    else if (a === '--type') opts.instanceType = argv[++i];
    else if (a === '--disk') opts.volumeGb = Number(argv[++i]);
    else if (a === '--spot') opts.spot = true;
    else if (a === '--on-demand') opts.spot = false;
    else if (a === '--name') opts.name = argv[++i];
    else if (a === '--rdp-cidr') opts.rdpCidr = argv[++i];
    else if (a === '--key-name') opts.keyName = argv[++i];
    else if (a === '--terminate') opts.terminate = argv[++i];
    else if (a === '--dry-run') opts.dryRun = true;
    else if (a === '-h' || a === '--help') {
      console.log(`Usage: node scripts/provision-aws-win-gpu.mjs [options]
  --region <region>      AWS region (default: eu-central-1 Frankfurt)
  --type <instanceType>  EC2 instance type (default: g5.2xlarge, 24 GB A10G)
  --disk <gb>            Root GP3 volume size in GB (default: 120)
  --spot / --on-demand   Use Spot (~$0.55/hr) or On-Demand (~$1.58/hr) (default: --spot)
  --rdp-cidr <cidr>      Allowed RDP CIDR (default: 0.0.0.0/0)
  --key-name <name>      Existing EC2 key pair (otherwise auto-created & saved locally)
  --terminate <id>       Terminate an existing EC2 instance ID
  --dry-run              Lookup AMI & print launch plan without creating resources`);
      process.exit(0);
    }
  }
  return opts;
}

function sha256Hex(str) {
  return crypto.createHash('sha256').update(str, 'utf8').digest('hex');
}
function hmac(key, msg) {
  return crypto.createHmac('sha256', key).update(msg, 'utf8').digest();
}

async function ec2Request(region, params) {
  const accessKey = process.env.AWS_ACCESS_KEY_ID;
  const secretKey = process.env.AWS_SECRET_ACCESS_KEY;
  const sessionToken = process.env.AWS_SESSION_TOKEN;
  if (!accessKey || !secretKey) {
    throw new Error('Missing AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY environment variables.');
  }

  const host = `ec2.${region}.amazonaws.com`;
  const endpoint = `https://${host}/`;
  const service = 'ec2';
  const now = new Date();
  const amzDate = now.toISOString().replace(/[:-]|\.\d{3}/g, '');
  const dateStamp = amzDate.slice(0, 8);

  const allParams = { Version: '2016-11-15', ...params };
  const body = Object.keys(allParams)
    .sort()
    .map((k) => `${encodeURIComponent(k)}=${encodeURIComponent(allParams[k])}`)
    .join('&');

  const headers = {
    'content-type': 'application/x-www-form-urlencoded; charset=utf-8',
    host,
    'x-amz-date': amzDate,
  };
  if (sessionToken) headers['x-amz-security-token'] = sessionToken;

  const signedHeaderKeys = Object.keys(headers).sort();
  const canonicalHeaders = signedHeaderKeys.map((k) => `${k}:${headers[k]}\n`).join('');
  const signedHeaders = signedHeaderKeys.join(';');
  const payloadHash = sha256Hex(body);

  const canonicalRequest = ['POST', '/', '', canonicalHeaders, signedHeaders, payloadHash].join('\n');
  const credentialScope = `${dateStamp}/${region}/${service}/aws4_request`;
  const stringToSign = ['AWS4-HMAC-SHA256', amzDate, credentialScope, sha256Hex(canonicalRequest)].join('\n');

  const kDate = hmac(`AWS4${secretKey}`, dateStamp);
  const kRegion = hmac(kDate, region);
  const kService = hmac(kRegion, service);
  const kSigning = hmac(kService, 'aws4_request');
  const signature = crypto.createHmac('sha256', kSigning).update(stringToSign, 'utf8').digest('hex');

  const authHeader = `AWS4-HMAC-SHA256 Credential=${accessKey}/${credentialScope}, SignedHeaders=${signedHeaders}, Signature=${signature}`;

  const res = await fetch(endpoint, {
    method: 'POST',
    headers: { ...headers, Authorization: authHeader },
    body,
  });
  const xml = await res.text();
  if (!res.ok) {
    const code = xml.match(/<Code>([^<]+)<\/Code>/)?.[1] || res.status;
    const msg = xml.match(/<Message>([^<]+)<\/Message>/)?.[1] || xml.slice(0, 400);
    throw new Error(`EC2 ${params.Action} failed (${code}): ${msg}`);
  }
  return xml;
}

function xmlTag(xml, tag) {
  return xml.match(new RegExp(`<${tag}>([^<]*)</${tag}>`))?.[1] || '';
}

function xmlBlocks(xml, tag) {
  const re = new RegExp(`<${tag}>([\\s\\S]*?)</${tag}>`, 'g');
  const out = [];
  let m;
  while ((m = re.exec(xml))) out.push(m[1]);
  return out;
}

function buildUserDataPs1(adminPass) {
  const script = `<powershell>
$ErrorActionPreference = 'Continue'
Start-Transcript -Path C:\\aristo-bootstrap.log -Append

# Set Administrator password for immediate RDP access
net user Administrator "${adminPass}"

# Ensure RDP is enabled in firewall
Enable-NetFirewallRule -DisplayGroup "Remote Desktop" -ErrorAction SilentlyContinue

# Install Git + Node.js LTS via winget (or direct MSI fallback)
$ProgressPreference = 'SilentlyContinue'
if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
  Invoke-WebRequest -UseBasicParsing "https://github.com/git-for-windows/git/releases/download/v2.47.1.windows.1/Git-2.47.1-64-bit.exe" -OutFile C:\\git-setup.exe
  Start-Process C:\\git-setup.exe -ArgumentList "/VERYSILENT /NORESTART" -Wait
}
if (-not (Get-Command node -ErrorAction SilentlyContinue)) {
  Invoke-WebRequest -UseBasicParsing "https://nodejs.org/dist/v22.14.0/node-v22.14.0-x64.msi" -OutFile C:\\node-setup.msi
  Start-Process msiexec.exe -ArgumentList "/i C:\\node-setup.msi /qn /norestart" -Wait
}

# Clone repo so setup-win-a5000-test-env.ps1 is ready immediately on RDP login
$env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")
if (-not (Test-Path C:\\afchat)) {
  & "C:\\Program Files\\Git\\cmd\\git.exe" clone https://github.com/dganos/afchat.git C:\\afchat
}

Stop-Transcript
</powershell>`;
  return Buffer.from(script, 'utf8').toString('base64');
}

async function findWindows2022Ami(region) {
  // Official Amazon Windows Server 2022 English Full Base AMI
  const xml = await ec2Request(region, {
    Action: 'DescribeImages',
    'Owner.1': 'amazon',
    'Filter.1.Name': 'name',
    'Filter.1.Value.1': 'Windows_Server-2022-English-Full-Base-*',
    'Filter.2.Name': 'architecture',
    'Filter.2.Value.1': 'x86_64',
    'Filter.3.Name': 'state',
    'Filter.3.Value.1': 'available',
  });
  const items = xmlBlocks(xml, 'item')
    .map((b) => ({
      id: xmlTag(b, 'imageId'),
      name: xmlTag(b, 'name'),
      created: xmlTag(b, 'creationDate'),
    }))
    .filter((i) => i.id)
    .sort((a, b) => b.created.localeCompare(a.created));
  if (!items.length) throw new Error(`No Windows Server 2022 AMI found in ${region}`);
  return items[0];
}

async function ensureSecurityGroup(region, rdpCidr) {
  const sgName = 'aristo-win-gpu-rdp';
  try {
    const desc = await ec2Request(region, {
      Action: 'DescribeSecurityGroups',
      'GroupName.1': sgName,
    });
    const id = xmlTag(desc, 'groupId');
    if (id) return id;
  } catch {
    // Does not exist yet; create it
  }
  const created = await ec2Request(region, {
    Action: 'CreateSecurityGroup',
    GroupName: sgName,
    GroupDescription: 'RDP access for Aristo Windows GPU test VM',
  });
  const sgId = xmlTag(created, 'groupId');
  await ec2Request(region, {
    Action: 'AuthorizeSecurityGroupIngress',
    GroupId: sgId,
    'IpPermissions.1.IpProtocol': 'tcp',
    'IpPermissions.1.FromPort': '3389',
    'IpPermissions.1.ToPort': '3389',
    'IpPermissions.1.IpRanges.1.CidrIp': rdpCidr,
  });
  return sgId;
}

async function ensureKeyPair(region, keyName) {
  const target = keyName || `aristo-win-gpu-${region}`;
  try {
    await ec2Request(region, { Action: 'DescribeKeyPairs', 'KeyName.1': target });
    return { keyName: target, pemPath: null };
  } catch {
    const created = await ec2Request(region, { Action: 'CreateKeyPair', KeyName: target });
    const pem = xmlTag(created, 'keyMaterial');
    const pemPath = path.resolve(process.cwd(), `${target}.pem`);
    fs.writeFileSync(pemPath, pem, { mode: 0o600 });
    return { keyName: target, pemPath };
  }
}

async function main() {
  const opts = parseArgs(process.argv);

  if (opts.terminate) {
    console.log(`==> Terminating ${opts.terminate} in ${opts.region}...`);
    await ec2Request(opts.region, {
      Action: 'TerminateInstances',
      'InstanceId.1': opts.terminate,
    });
    console.log('OK: Termination requested.');
    return;
  }

  console.log(`==> Looking up latest Windows Server 2022 AMI in ${opts.region}...`);
  const ami = await findWindows2022Ami(opts.region);
  console.log(`    AMI: ${ami.id} (${ami.name})`);

  if (opts.dryRun) {
    console.log('Dry-run plan:', JSON.stringify({ ...opts, ami }, null, 2));
    return;
  }

  const sgId = await ensureSecurityGroup(opts.region, opts.rdpCidr);
  const { keyName, pemPath } = await ensureKeyPair(opts.region, opts.keyName);
  const adminPass = `Aristo!${crypto.randomBytes(6).toString('hex')}9A`;

  const launchParams = {
    Action: 'RunInstances',
    ImageId: ami.id,
    InstanceType: opts.instanceType,
    MinCount: '1',
    MaxCount: '1',
    KeyName: keyName,
    'SecurityGroupId.1': sgId,
    UserData: buildUserDataPs1(adminPass),
    'BlockDeviceMapping.1.DeviceName': '/dev/sda1',
    'BlockDeviceMapping.1.Ebs.VolumeSize': String(opts.volumeGb),
    'BlockDeviceMapping.1.Ebs.VolumeType': 'gp3',
    'BlockDeviceMapping.1.Ebs.DeleteOnTermination': 'true',
    'TagSpecification.1.ResourceType': 'instance',
    'TagSpecification.1.Tag.1.Key': 'Name',
    'TagSpecification.1.Tag.1.Value': opts.name,
  };
  if (opts.spot) {
    launchParams['InstanceMarketOptions.MarketType'] = 'spot';
    launchParams['InstanceMarketOptions.SpotOptions.SpotInstanceType'] = 'one-time';
  }

  console.log(`==> Launching ${opts.instanceType} (${opts.spot ? 'Spot' : 'On-Demand'}) in ${opts.region}...`);
  const runXml = await ec2Request(opts.region, launchParams);
  const instanceId = xmlTag(runXml, 'instanceId');
  console.log(`    Instance ID: ${instanceId}`);

  // Poll until running + public IP assigned
  let publicIp = '';
  let state = '';
  for (let attempt = 0; attempt < 60; attempt++) {
    await new Promise((r) => setTimeout(r, 5000));
    const descXml = await ec2Request(opts.region, {
      Action: 'DescribeInstances',
      'InstanceId.1': instanceId,
    });
    const instBlock = xmlBlocks(descXml, 'instancesSet')[0] || descXml;
    state = xmlTag(instBlock, 'name');
    publicIp = xmlTag(instBlock, 'ipAddress');
    process.stdout.write(`    [${attempt * 5}s] state=${state} ip=${publicIp || 'pending'}\n`);
    if (state === 'running' && publicIp) break;
  }

  console.log('\n============================================================');
  console.log('Aristo Windows GPU Test VM is READY (wait ~2 min for RDP boot)');
  console.log('============================================================');
  console.log(`Region:        ${opts.region}`);
  console.log(`Instance ID:   ${instanceId}`);
  console.log(`Instance Type: ${opts.instanceType} (NVIDIA A10G 24 GB)`);
  console.log(`RDP Address:   ${publicIp}:3389`);
  console.log(`Username:      Administrator`);
  console.log(`Password:      ${adminPass}`);
  if (pemPath) console.log(`Key Pair PEM:  ${pemPath}`);
  console.log('\nInside Windows PowerShell (after RDP login):');
  console.log('  1) Install NVIDIA GRID driver (if nvidia-smi is not present yet):');
  console.log('     https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/install-nvidia-driver.html#nvidia-GRID-driver');
  console.log('  2) Run Aristo A5000/24GB setup & E2E verification:');
  console.log('     cd C:\\afchat');
  console.log('     powershell -ExecutionPolicy Bypass -File scripts\\setup-win-a5000-test-env.ps1 -Verify');
  console.log(`\nTerminate when finished:\n  node scripts/provision-aws-win-gpu.mjs --region ${opts.region} --terminate ${instanceId}`);
}

main().catch((err) => {
  console.error('ERROR:', err.message || err);
  process.exit(1);
});
