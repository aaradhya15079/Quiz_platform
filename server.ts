import crypto from 'crypto';
import dotenv from 'dotenv';
import express, { type NextFunction, type Request, type Response } from 'express';
import fs from 'fs';
import multer from 'multer';
import path from 'path';
import { fileURLToPath } from 'url';
import {
  type PublicUser,
  type SavedQuizRecord,
  authenticateAccount,
  beginOrReuseGenerationOperation,
  completeGenerationOperation,
  createSession,
  failGenerationOperation,
  getActiveOperationForUser,
  getOperationByIdForUser,
  getOperationByKeyForUser,
  getQuotaStatus,
  getSavedQuizForUser,
  getUserBySessionToken,
  initDatabase,
  listSavedQuizzesForUser,
  registerAccount,
  revokeSession,
  saveGeneratedQuiz,
  updateAccountProfile,
  updateOperationStage,
} from './server/database.ts';
import {
  type AnalyzedDocument,
  MAX_UPLOAD_BYTES,
  parsePastedStudyMaterial,
  parseUploadedDocument,
} from './server/documentParser.ts';
import { mapAiError } from './server/geminiClient.ts';
import {
  generateResearchedPracticeQuiz,
  generateStrictDocumentQuiz,
} from './server/quizGenerator.ts';

dotenv.config();
initDatabase();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PORT = Number(process.env.PORT || 3000);
const isProduction = process.env.NODE_ENV === 'production';

const SESSION_COOKIE_NAME = 'quizora_sid';

interface AuthenticatedRequest extends Request {
  user?: PublicUser;
  sessionToken?: string;
}

// Bounded server-side store keeping strictly the LATEST active document per authenticated userId
const latestDocumentByUser = new Map<string, AnalyzedDocument>();
const MAX_CACHED_USERS = 200;

function setLatestUserDocument(userId: string, doc: AnalyzedDocument): void {
  latestDocumentByUser.delete(userId);
  if (latestDocumentByUser.size >= MAX_CACHED_USERS) {
    const oldestKey = latestDocumentByUser.keys().next().value;
    if (oldestKey) latestDocumentByUser.delete(oldestKey);
  }
  latestDocumentByUser.set(userId, doc);
}

// ==================== COOKIE, CSRF, AUTH & RATE-LIMIT MIDDLEWARE ====================

function parseCookies(cookieHeader: string | undefined): Record<string, string> {
  const result: Record<string, string> = {};
  if (!cookieHeader) return result;
  for (const part of cookieHeader.split(';')) {
    const idx = part.indexOf('=');
    if (idx <= 0) continue;
    const key = part.slice(0, idx).trim();
    const val = part.slice(idx + 1).trim();
    if (key) {
      try {
        result[key] = decodeURIComponent(val);
      } catch {
        result[key] = val;
      }
    }
  }
  return result;
}

function isHttpsRequest(req: Request): boolean {
  const xfProto = String(req.headers['x-forwarded-proto'] || '').split(',')[0].trim().toLowerCase();
  return req.secure || xfProto === 'https';
}

function setSessionCookie(req: Request, res: Response, token: string): void {
  const https = isHttpsRequest(req);
  const parts = [
    `${SESSION_COOKIE_NAME}=${encodeURIComponent(token)}`,
    'Path=/',
    'HttpOnly',
    'Max-Age=604800',
  ];
  if (https) {
    parts.push('Secure', 'SameSite=None', 'Partitioned');
  } else {
    parts.push('SameSite=Lax');
  }
  res.setHeader('Set-Cookie', parts.join('; '));
}

function clearSessionCookie(req: Request, res: Response): void {
  const https = isHttpsRequest(req);
  const parts = [`${SESSION_COOKIE_NAME}=`, 'Path=/', 'HttpOnly', 'Max-Age=0'];
  if (https) {
    parts.push('Secure', 'SameSite=None', 'Partitioned');
  } else {
    parts.push('SameSite=Lax');
  }
  res.setHeader('Set-Cookie', parts.join('; '));
}

function extractSessionToken(req: Request): string | undefined {
  const authHeader = String(req.headers.authorization || '').trim();
  if (authHeader.toLowerCase().startsWith('bearer ')) {
    const bearer = authHeader.slice(7).trim();
    if (bearer.length >= 16) return bearer;
  }
  const cookies = parseCookies(req.headers.cookie);
  return cookies[SESSION_COOKIE_NAME];
}

function csrfGuard(req: Request, res: Response, next: NextFunction): void {
  const method = req.method.toUpperCase();
  if (method === 'GET' || method === 'HEAD' || method === 'OPTIONS') {
    next();
    return;
  }

  // Verify custom header OR same-origin Origin header on state-changing requests
  const requestedWith = String(req.headers['x-requested-with'] || '').trim();
  if (requestedWith === 'Quizora' || requestedWith === 'XMLHttpRequest') {
    next();
    return;
  }

  const origin = String(req.headers.origin || '').trim();
  const host = String(req.headers['x-forwarded-host'] || req.headers.host || '').trim();
  if (origin && host) {
    try {
      const originHost = new URL(origin).host;
      if (originHost === host) {
        next();
        return;
      }
    } catch {
      // Invalid origin falls through to 403
    }
  }

  // Allow non-cookie Bearer-authenticated API clients cleanly
  const authHeader = String(req.headers.authorization || '').trim();
  if (authHeader.toLowerCase().startsWith('bearer ')) {
    next();
    return;
  }

  res.status(403).json({
    error: 'Request blocked by CSRF protection. Please reload the page and try again.',
    code: 'CSRF_REJECTED',
  });
}

function requireAuth(req: AuthenticatedRequest, res: Response, next: NextFunction): void {
  const token = extractSessionToken(req);
  const user = getUserBySessionToken(token);
  if (!user) {
    res.status(401).json({
      error: 'Authentication required. Please log in to continue.',
      code: 'UNAUTHORIZED',
    });
    return;
  }
  req.user = user;
  req.sessionToken = token;
  next();
}

// Sliding-window in-memory rate limiter
function createRateLimiter(maxRequests: number, windowMs: number, code: string, message: string) {
  const hits = new Map<string, number[]>();
  return (req: AuthenticatedRequest, res: Response, next: NextFunction): void => {
    const key = req.user?.id || req.ip || 'unknown';
    const now = Date.now();
    const cutoff = now - windowMs;
    const recent = (hits.get(key) || []).filter((ts) => ts > cutoff);
    if (recent.length >= maxRequests) {
      const retryAfter = Math.max(1, Math.ceil((recent[0] + windowMs - now) / 1000));
      res.setHeader('Retry-After', String(retryAfter));
      res.status(429).json({ error: message, code, retryAfterSeconds: retryAfter });
      return;
    }
    recent.push(now);
    hits.set(key, recent);
    if (hits.size > 2000) {
      const firstKey = hits.keys().next().value;
      if (firstKey) hits.delete(firstKey);
    }
    next();
  };
}

const authRateLimit = createRateLimiter(
  30,
  15 * 60 * 1000,
  'AUTH_RATE_LIMITED',
  'Too many authentication attempts. Please wait a few minutes and try again.'
);

const generationRateLimit = createRateLimiter(
  30,
  10 * 60 * 1000,
  'REQUEST_RATE_LIMITED',
  'Too many quiz generation requests in a short time. Please wait a moment and try again.'
);

// ==================== VALIDATORS ====================

function validateDifficulty(val: unknown): 'Easy' | 'Medium' | 'Hard' {
  if (val === 'Easy' || val === 'Hard') return val;
  return 'Medium';
}

function validateQuestionType(val: unknown): 'MCQ' | 'Multiple Select' | 'True/False' | 'Mixed' {
  if (val === 'MCQ' || val === 'Multiple Select' || val === 'True/False' || val === 'Mixed') {
    return val;
  }
  return 'Mixed';
}

function sanitizeIdempotencyKey(raw: unknown): string {
  const cleaned = String(raw || '')
    .trim()
    .replace(/[^a-zA-Z0-9_-]/g, '')
    .slice(0, 80);
  if (cleaned.length >= 8) return cleaned;
  return `auto_${Date.now()}_${crypto.randomBytes(6).toString('hex')}`;
}

function cleanDisplayTitle(input: string, maxLen = 50): string {
  return String(input || '')
    .replace(/[\u0000-\u001F\u007F]/g, '')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, maxLen);
}

/**
 * Validates that every generated question has valid structure before saving & committing quota.
 */
function assertValidSavedQuestions(questions: SavedQuizRecord['questions']): void {
  if (!Array.isArray(questions) || questions.length === 0) {
    const err = new Error('Generated quiz contained no valid questions.') as Error & {
      statusCode?: number;
      code?: string;
    };
    err.statusCode = 502;
    err.code = 'EMPTY_GENERATION';
    throw err;
  }

  for (const q of questions) {
    if (!q.prompt || q.prompt.trim().length < 5) {
      throw Object.assign(new Error('Invalid question prompt in generated quiz.'), {
        statusCode: 502,
        code: 'INVALID_AI_OUTPUT',
      });
    }
    if (!Array.isArray(q.options) || q.options.length < 2) {
      throw Object.assign(new Error('Invalid answer options in generated quiz.'), {
        statusCode: 502,
        code: 'INVALID_AI_OUTPUT',
      });
    }
    if (
      !Array.isArray(q.correctIndices) ||
      q.correctIndices.length === 0 ||
      q.correctIndices.some((i) => !Number.isInteger(i) || i < 0 || i >= q.options.length)
    ) {
      throw Object.assign(new Error('Invalid correct answer index in generated quiz.'), {
        statusCode: 502,
        code: 'INVALID_AI_OUTPUT',
      });
    }
    if (!q.explanation || q.explanation.trim().length < 5) {
      throw Object.assign(new Error('Missing explanation in generated quiz.'), {
        statusCode: 502,
        code: 'INVALID_AI_OUTPUT',
      });
    }
  }
}

const GENERATION_JOB_HARD_DEADLINE_MS = 55_000;

function raceWithJobDeadline<T>(work: Promise<T>, deadlineMs = GENERATION_JOB_HARD_DEADLINE_MS): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const timer = setTimeout(() => {
      const err = new Error(
        'Quiz generation timed out while waiting for the AI service. Your generation slot was released—please try again.'
      ) as Error & { statusCode?: number; status?: number; code?: string };
      err.statusCode = 504;
      err.status = 504;
      err.code = 'GENERATION_TIMEOUT';
      reject(err);
    }, deadlineMs);

    work.then(
      (value) => {
        clearTimeout(timer);
        resolve(value);
      },
      (err) => {
        clearTimeout(timer);
        reject(err);
      }
    );
  });
}

const upload = multer({
  storage: multer.memoryStorage(),
  limits: {
    fileSize: MAX_UPLOAD_BYTES,
    files: 1,
  },
});

async function startServer(): Promise<void> {
  const app = express();
  app.set('trust proxy', 1);
  app.disable('x-powered-by');
  app.use(express.json({ limit: '1mb' }));

  // Basic security headers (compatible with AI Studio iframe preview)
  app.use((_req, res, next) => {
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('Referrer-Policy', 'strict-origin-when-cross-origin');
    next();
  });

  // Apply CSRF guard to all /api/* routes
  app.use('/api', csrfGuard);

  // ==================== HEALTH ====================
  app.get('/api/health', (_req, res) => {
    const aiReady = Boolean(
      process.env.GEMINI_API_KEY && process.env.GEMINI_API_KEY !== 'MY_GEMINI_API_KEY'
    );
    res.json({ status: 'ok', aiReady });
  });

  // ==================== AUTHENTICATION ROUTES ====================

  app.post('/api/auth/register', authRateLimit, (req, res) => {
    const fullName = typeof req.body?.fullName === 'string' ? req.body.fullName : '';
    const email = typeof req.body?.email === 'string' ? req.body.email : '';
    const password = typeof req.body?.password === 'string' ? req.body.password : '';

    const result = registerAccount({ fullName, email, password });
    if (!result.ok) {
      res.status(result.status).json({ error: result.message, code: result.code });
      return;
    }

    const session = createSession(result.user.id);
    setSessionCookie(req, res, session.token);
    res.status(201).json({
      user: result.user,
      sessionToken: session.token,
      quota: getQuotaStatus(result.user.id),
    });
  });

  app.post('/api/auth/login', authRateLimit, (req, res) => {
    const email = typeof req.body?.email === 'string' ? req.body.email : '';
    const password = typeof req.body?.password === 'string' ? req.body.password : '';

    const result = authenticateAccount({ email, password });
    if (!result.ok) {
      res.status(result.status).json({ error: result.message, code: result.code });
      return;
    }

    const session = createSession(result.user.id);
    setSessionCookie(req, res, session.token);
    res.json({
      user: result.user,
      sessionToken: session.token,
      quota: getQuotaStatus(result.user.id),
    });
  });

  app.post('/api/auth/logout', (req: AuthenticatedRequest, res) => {
    const token = extractSessionToken(req);
    revokeSession(token);
    clearSessionCookie(req, res);
    res.json({ ok: true });
  });

  app.get('/api/auth/me', (req: AuthenticatedRequest, res) => {
    const token = extractSessionToken(req);
    const user = getUserBySessionToken(token);
    if (!user) {
      res.status(401).json({ error: 'Not signed in.', code: 'UNAUTHORIZED' });
      return;
    }
    res.json({
      user,
      quota: getQuotaStatus(user.id),
      activeOperation: getActiveOperationForUser(user.id),
    });
  });

  app.patch('/api/auth/profile', requireAuth, (req: AuthenticatedRequest, res) => {
    const updated = updateAccountProfile(req.user!.id, {
      fullName: typeof req.body?.fullName === 'string' ? req.body.fullName : undefined,
      selectedSubject:
        req.body?.selectedSubject === 'python' ||
        req.body?.selectedSubject === 'webdev' ||
        req.body?.selectedSubject === null
          ? req.body.selectedSubject
          : undefined,
      dailyGoal: req.body?.dailyGoal !== undefined ? Number(req.body.dailyGoal) : undefined,
    });

    if (!updated) {
      res.status(404).json({ error: 'Account not found.', code: 'ACCOUNT_NOT_FOUND' });
      return;
    }
    res.json({ user: updated });
  });

  // ==================== DOCUMENT ANALYSIS (AUTHENTICATED & USER-SCOPED) ====================

  app.post('/api/notes/analyze', requireAuth, (req: AuthenticatedRequest, res) => {
    upload.single('file')(req, res, async (uploadErr) => {
      if (uploadErr) {
        const message =
          uploadErr instanceof multer.MulterError && uploadErr.code === 'LIMIT_FILE_SIZE'
            ? 'File exceeds the 10 MB upload size limit.'
            : 'Upload failed. Please upload a valid PDF, PPT, PPTX, or TXT file.';
        res.status(400).json({ error: message, code: 'UPLOAD_FAILED' });
        return;
      }

      try {
        const userId = req.user!.id;
        const pastedText = typeof req.body?.pastedText === 'string' ? req.body.pastedText : '';
        const pastedTitle = typeof req.body?.pastedTitle === 'string' ? req.body.pastedTitle : '';

        let analyzed: AnalyzedDocument;

        if (req.file) {
          analyzed = await parseUploadedDocument({
            buffer: req.file.buffer,
            originalName: req.file.originalname,
            userKey: userId,
          });
        } else if (pastedText.trim().length > 0) {
          analyzed = parsePastedStudyMaterial({
            text: pastedText,
            title: pastedTitle,
            userKey: userId,
          });
        } else {
          res.status(400).json({
            error: 'Please upload a study document (PDF, PPT, PPTX, TXT) or paste your study notes.',
            code: 'MISSING_INPUT',
          });
          return;
        }

        // Strictly replace any previous active document for this authenticated user
        setLatestUserDocument(userId, analyzed);

        res.json({
          documentId: analyzed.documentId,
          fileName: analyzed.fileName,
          sourceType: analyzed.sourceType,
          fileSizeBytes: analyzed.fileSizeBytes,
          uploadedAt: analyzed.uploadedAt,
          totalUnits: analyzed.totalUnits,
          readableUnits: analyzed.readableUnits,
          unreadableUnits: analyzed.unreadableUnits,
          wordCount: analyzed.wordCount,
          concepts: analyzed.concepts,
          previewText: analyzed.previewText,
        });
      } catch (err) {
        const message =
          err instanceof Error
            ? err.message
            : 'Unable to extract readable content from this document.';
        res.status(422).json({ error: message, code: 'EXTRACTION_FAILED' });
      }
    });
  });

  // ==================== IDEMPOTENT DOCUMENT QUIZ GENERATION ====================

  app.post('/api/notes/generate-quiz', requireAuth, generationRateLimit, async (req: AuthenticatedRequest, res) => {
    const userId = req.user!.id;
    const documentId = String(req.body?.documentId || '').trim();
    const subjectId = req.body?.subjectId === 'webdev' ? 'webdev' : 'python';
    const subjectName = subjectId === 'webdev' ? 'Web Development' : 'Python Programming';
    const difficulty = validateDifficulty(req.body?.difficulty);
    const count = Math.min(20, Math.max(3, Number(req.body?.count) || 10));
    const questionType = validateQuestionType(req.body?.questionType);
    const timerMinutes = Math.min(90, Math.max(1, Number(req.body?.timerMinutes) || 10));
    const idempotencyKey = sanitizeIdempotencyKey(
      req.headers['x-idempotency-key'] || req.body?.idempotencyKey
    );
    const excludeFingerprints = Array.isArray(req.body?.excludeFingerprints)
      ? req.body.excludeFingerprints.map((s: unknown) => String(s)).slice(-100)
      : [];
    const excludePrompts = Array.isArray(req.body?.excludePrompts)
      ? req.body.excludePrompts.map((s: unknown) => String(s).slice(0, 180)).slice(-40)
      : [];

    const activeDoc = latestDocumentByUser.get(userId);
    if (!activeDoc || (documentId && activeDoc.documentId !== documentId)) {
      res.status(404).json({
        error:
          'No active analyzed document found for your session. Please upload or paste your latest study notes first.',
        code: 'DOCUMENT_NOT_FOUND',
      });
      return;
    }

    const opResult = beginOrReuseGenerationOperation({
      userId,
      idempotencyKey,
      kind: 'notes',
    });

    if (opResult.action === 'existing_completed' && opResult.quiz) {
      res.status(200).json({
        status: 'completed',
        jobId: opResult.operation.operationId,
        operationId: opResult.operation.operationId,
        idempotencyKey,
        quizId: opResult.quiz.id,
        quiz: opResult.quiz,
        questions: opResult.quiz.questions,
        warning: opResult.quiz.warning,
        quota: getQuotaStatus(userId),
        reused: true,
      });
      return;
    }

    if (opResult.action === 'existing_processing') {
      res.status(202).json({
        status: 'processing',
        jobId: opResult.operation.operationId,
        operationId: opResult.operation.operationId,
        idempotencyKey,
        stage: opResult.operation.stage,
        stageMessage: opResult.operation.stageMessage,
        pollUrl: `/api/generation/status/${encodeURIComponent(opResult.operation.operationId)}`,
        quota: getQuotaStatus(userId),
      });
      return;
    }

    if (opResult.action === 'concurrent_in_progress') {
      res.status(409).json({
        status: 'processing',
        code: 'GENERATION_IN_PROGRESS',
        error: 'A quiz is already being generated for your account. Please wait for it to finish.',
        jobId: opResult.operation.operationId,
        operationId: opResult.operation.operationId,
        idempotencyKey: opResult.operation.idempotencyKey,
        stage: opResult.operation.stage,
        stageMessage: opResult.operation.stageMessage,
        pollUrl: `/api/generation/status/${encodeURIComponent(opResult.operation.operationId)}`,
        quota: getQuotaStatus(userId),
      });
      return;
    }

    if (opResult.action === 'quota_exceeded') {
      res.status(429).json({
        error: `Daily quiz generation limit reached (${opResult.quota.used}/${opResult.quota.limit}). Please try again later or practice your saved quizzes in My Quizzes.`,
        code: 'DAILY_QUOTA_EXCEEDED',
        quota: opResult.quota,
      });
      return;
    }

    const operation = opResult.operation;
    updateOperationStage(operation, 'preparing', 'Queued document quiz generation...');

    // Launch non-blocking background job with a hard deadline and guaranteed error/quota cleanup.
    // The HTTP POST immediately returns 202 with jobId so slow AI calls NEVER stall browser/proxy sockets.
    void (async () => {
      try {
        await raceWithJobDeadline(
          (async (): Promise<SavedQuizRecord> => {
            const result = await generateStrictDocumentQuiz({
              document: activeDoc,
              subjectId,
              difficulty,
              count,
              questionType,
              excludeFingerprints,
              excludePrompts,
              onStage: (stage, msg) => updateOperationStage(operation, stage, msg),
            });

            if (operation.status !== 'processing') {
              throw Object.assign(new Error('Generation job already terminated.'), {
                statusCode: 504,
                code: 'GENERATION_TIMEOUT',
              });
            }

            updateOperationStage(operation, 'validating', 'Validating generated quiz structure...');
            assertValidSavedQuestions(result.questions);

            updateOperationStage(operation, 'saving', 'Saving your quiz and preparing exam view...');
            const docName = result.documentSummary?.fileName || activeDoc.fileName || 'Study Notes';
            const quizId = `quiz_notes_${Date.now()}_${crypto.randomBytes(4).toString('hex')}`;
            const durationSeconds = Math.max(60, Math.round(timerMinutes * 60));

            const savedQuiz = saveGeneratedQuiz({
              id: quizId,
              ownerId: userId,
              title: `Notes Quiz: ${cleanDisplayTitle(docName.replace(/\.[^.]+$/, '').replace(/[_-]+/g, ' '), 46)}`,
              source: 'notes',
              sourceLabel: `Strictly grounded in "${docName}"`,
              sourceFiles: [docName],
              researchSources: [],
              searchQueries: [],
              examPattern: 'Document Grounded Assessment',
              subjectId,
              subjectName,
              topic: docName,
              difficulty,
              questionType,
              questionCount: result.questions.length,
              durationSeconds,
              questions: result.questions,
              warning: result.warning || '',
              operationId: operation.operationId,
            });

            // Commit application-level quota ONLY AFTER validation & persistent save succeed!
            completeGenerationOperation(operation, savedQuiz);
            return savedQuiz;
          })()
        );
      } catch (err) {
        const custom = err as Error & { statusCode?: number; code?: string };
        let status = 502;
        let code = 'AI_UPSTREAM_ERROR';
        let message = 'Unable to generate quiz from your document. Your generation slot was released.';
        let retryAfterSeconds: number | undefined;

        if (
          custom.code === 'POOL_EXHAUSTED' ||
          custom.code === 'INSUFFICIENT_DOCUMENT_CONTENT' ||
          custom.code === 'MALFORMED_AI_RESPONSE' ||
          custom.code === 'INVALID_AI_OUTPUT' ||
          custom.code === 'EMPTY_GENERATION' ||
          custom.code === 'GENERATION_TIMEOUT'
        ) {
          status = custom.statusCode || (custom.code === 'GENERATION_TIMEOUT' ? 504 : 422);
          code = custom.code;
          message = custom.message;
        } else {
          const mapped = mapAiError(err);
          status = mapped.status;
          code = mapped.code;
          message = mapped.message;
          retryAfterSeconds = mapped.retryAfterSeconds;
        }

        failGenerationOperation(operation, message, code, status, retryAfterSeconds);
      }
    })();

    res.status(202).json({
      status: 'processing',
      jobId: operation.operationId,
      operationId: operation.operationId,
      idempotencyKey,
      stage: operation.stage,
      stageMessage: operation.stageMessage,
      pollUrl: `/api/generation/status/${encodeURIComponent(operation.operationId)}`,
      quota: getQuotaStatus(userId),
    });
  });

  // ==================== IDEMPOTENT AI PRACTICE QUIZ GENERATION ====================

  app.post('/api/practice/generate', requireAuth, generationRateLimit, async (req: AuthenticatedRequest, res) => {
    const userId = req.user!.id;
    const subjectId = req.body?.subjectId === 'webdev' ? 'webdev' : 'python';
    const subjectName = subjectId === 'webdev' ? 'Web Development' : 'Python Programming';
    const shortSubject = subjectId === 'webdev' ? 'Web Dev' : 'Python';
    const topic = String(req.body?.topic || '')
      .replace(/[\u0000-\u001F\u007F]/g, '')
      .trim()
      .slice(0, 80);

    if (!topic || topic.length < 2) {
      res.status(400).json({
        error: 'Please choose a specific topic so Quizora can research targeted exam questions.',
        code: 'TOPIC_REQUIRED',
      });
      return;
    }

    const difficulty = validateDifficulty(req.body?.difficulty);
    const count = Math.min(20, Math.max(5, Number(req.body?.count) || 10));
    const questionType = validateQuestionType(req.body?.questionType);
    const timerMinutes = Math.min(90, Math.max(1, Number(req.body?.timerMinutes) || 10));
    const examPattern = String(req.body?.examPattern || 'Standard Practice')
      .replace(/[\u0000-\u001F\u007F]/g, '')
      .trim()
      .slice(0, 60);
    const expandSearch = Boolean(req.body?.expandSearch);
    const idempotencyKey = sanitizeIdempotencyKey(
      req.headers['x-idempotency-key'] || req.body?.idempotencyKey
    );
    const excludeFingerprints = Array.isArray(req.body?.excludeFingerprints)
      ? req.body.excludeFingerprints.map((s: unknown) => String(s)).slice(-150)
      : [];
    const excludePrompts = Array.isArray(req.body?.excludePrompts)
      ? req.body.excludePrompts.map((s: unknown) => String(s).slice(0, 180)).slice(-40)
      : [];

    const opResult = beginOrReuseGenerationOperation({
      userId,
      idempotencyKey,
      kind: 'practice',
    });

    if (opResult.action === 'existing_completed' && opResult.quiz) {
      res.status(200).json({
        status: 'completed',
        jobId: opResult.operation.operationId,
        operationId: opResult.operation.operationId,
        idempotencyKey,
        quizId: opResult.quiz.id,
        quiz: opResult.quiz,
        questions: opResult.quiz.questions,
        sources: opResult.quiz.researchSources,
        searchQueries: opResult.quiz.searchQueries,
        warning: opResult.quiz.warning,
        quota: getQuotaStatus(userId),
        reused: true,
      });
      return;
    }

    if (opResult.action === 'existing_processing') {
      res.status(202).json({
        status: 'processing',
        jobId: opResult.operation.operationId,
        operationId: opResult.operation.operationId,
        idempotencyKey,
        stage: opResult.operation.stage,
        stageMessage: opResult.operation.stageMessage,
        pollUrl: `/api/generation/status/${encodeURIComponent(opResult.operation.operationId)}`,
        quota: getQuotaStatus(userId),
      });
      return;
    }

    if (opResult.action === 'concurrent_in_progress') {
      res.status(409).json({
        status: 'processing',
        code: 'GENERATION_IN_PROGRESS',
        error: 'A quiz is already being generated for your account. Please wait for it to finish.',
        jobId: opResult.operation.operationId,
        operationId: opResult.operation.operationId,
        idempotencyKey: opResult.operation.idempotencyKey,
        stage: opResult.operation.stage,
        stageMessage: opResult.operation.stageMessage,
        pollUrl: `/api/generation/status/${encodeURIComponent(opResult.operation.operationId)}`,
        quota: getQuotaStatus(userId),
      });
      return;
    }

    if (opResult.action === 'quota_exceeded') {
      res.status(429).json({
        error: `Daily quiz generation limit reached (${opResult.quota.used}/${opResult.quota.limit}). Please try again later or practice your saved quizzes in My Quizzes.`,
        code: 'DAILY_QUOTA_EXCEEDED',
        quota: opResult.quota,
      });
      return;
    }

    const operation = opResult.operation;
    updateOperationStage(operation, 'preparing', `Queued "${topic}" practice quiz generation...`);

    // Launch non-blocking background job with hard 55s deadline and guaranteed quota release on failure
    void (async () => {
      try {
        await raceWithJobDeadline(
          (async (): Promise<SavedQuizRecord> => {
            const result = await generateResearchedPracticeQuiz({
              subjectId,
              subjectName,
              topic,
              difficulty,
              count,
              questionType,
              examPattern,
              excludeFingerprints,
              excludePrompts,
              expandSearch,
              onStage: (stage, msg) => updateOperationStage(operation, stage, msg),
            });

            if (operation.status !== 'processing') {
              throw Object.assign(new Error('Generation job already terminated.'), {
                statusCode: 504,
                code: 'GENERATION_TIMEOUT',
              });
            }

            updateOperationStage(operation, 'validating', 'Validating generated quiz structure...');
            assertValidSavedQuestions(result.questions);

            updateOperationStage(operation, 'saving', 'Saving your quiz and preparing exam view...');
            const quizId = `quiz_practice_${Date.now()}_${crypto.randomBytes(4).toString('hex')}`;
            const durationSeconds = Math.max(60, Math.round(timerMinutes * 60));

            const savedQuiz = saveGeneratedQuiz({
              id: quizId,
              ownerId: userId,
              title: `${shortSubject}: ${cleanDisplayTitle(topic, 46)}`,
              source: 'practice',
              sourceLabel:
                result.sources.length > 0
                  ? `Researched from ${result.sources.length} verified online ${result.sources.length === 1 ? 'source' : 'sources'}`
                  : 'Topic-specific AI generation',
              sourceFiles: [],
              researchSources: result.sources,
              searchQueries: result.searchQueries,
              examPattern: examPattern || 'Standard Practice',
              subjectId,
              subjectName,
              topic,
              difficulty,
              questionType,
              questionCount: result.questions.length,
              durationSeconds,
              questions: result.questions,
              warning: result.warning || '',
              operationId: operation.operationId,
            });

            completeGenerationOperation(operation, savedQuiz);
            return savedQuiz;
          })()
        );
      } catch (err) {
        const custom = err as Error & { statusCode?: number; code?: string };
        let status = 502;
        let code = 'AI_UPSTREAM_ERROR';
        let message = 'Unable to generate practice quiz right now. Your generation slot was released.';
        let retryAfterSeconds: number | undefined;

        if (
          custom.code === 'POOL_EXHAUSTED' ||
          custom.code === 'EMPTY_GENERATION' ||
          custom.code === 'MALFORMED_AI_RESPONSE' ||
          custom.code === 'INVALID_AI_OUTPUT' ||
          custom.code === 'RESEARCH_UNAVAILABLE' ||
          custom.code === 'GENERATION_TIMEOUT'
        ) {
          status = custom.statusCode || (custom.code === 'GENERATION_TIMEOUT' ? 504 : 422);
          code = custom.code;
          message = custom.message;
        } else {
          const mapped = mapAiError(err);
          status = mapped.status;
          code = mapped.code;
          message = mapped.message;
          retryAfterSeconds = mapped.retryAfterSeconds;
        }

        failGenerationOperation(operation, message, code, status, retryAfterSeconds);
      }
    })();

    res.status(202).json({
      status: 'processing',
      jobId: operation.operationId,
      operationId: operation.operationId,
      idempotencyKey,
      stage: operation.stage,
      stageMessage: operation.stageMessage,
      pollUrl: `/api/generation/status/${encodeURIComponent(operation.operationId)}`,
      quota: getQuotaStatus(userId),
    });
  });

  // ==================== GENERATION STATUS & SAVED QUIZZES (OWNER-VERIFIED) ====================

  app.get('/api/generation/active', requireAuth, (req: AuthenticatedRequest, res) => {
    const userId = req.user!.id;
    const op = getActiveOperationForUser(userId);
    res.json({
      activeOperation: op,
      quota: getQuotaStatus(userId),
    });
  });

  app.get('/api/generation/status/:keyOrId', requireAuth, (req: AuthenticatedRequest, res) => {
    const userId = req.user!.id;
    const keyOrId = String(req.params.keyOrId || '').trim();
    const op =
      getOperationByIdForUser(keyOrId, userId) || getOperationByKeyForUser(keyOrId, userId);

    if (!op) {
      res.status(404).json({ error: 'Generation operation not found.', code: 'OPERATION_NOT_FOUND' });
      return;
    }

    const quiz = op.quizId ? getSavedQuizForUser(op.quizId, userId) : null;
    res.json({
      status: op.status,
      jobId: op.operationId,
      operationId: op.operationId,
      idempotencyKey: op.idempotencyKey,
      kind: op.kind,
      stage: op.stage,
      stageMessage: op.stageMessage,
      quizId: op.quizId,
      quiz: op.status === 'completed' ? quiz : null,
      error: op.error,
      code: op.errorCode,
      retryAfterSeconds: op.retryAfterSeconds,
      quota: getQuotaStatus(userId),
    });
  });

  app.get('/api/quizzes', requireAuth, (req: AuthenticatedRequest, res) => {
    const userId = req.user!.id;
    res.json({
      quizzes: listSavedQuizzesForUser(userId),
      quota: getQuotaStatus(userId),
    });
  });

  app.get('/api/quizzes/:quizId', requireAuth, (req: AuthenticatedRequest, res) => {
    const userId = req.user!.id;
    const quizId = String(req.params.quizId || '').trim();
    const quiz = getSavedQuizForUser(quizId, userId);
    if (!quiz) {
      // Return 404 for both missing and unauthorized quizzes to avoid leaking existence
      res.status(404).json({
        error: 'Quiz not found or you do not have permission to access it.',
        code: 'QUIZ_NOT_FOUND',
      });
      return;
    }
    res.json({ quiz });
  });

  // Frontend Hosting (Vite middleware in dev, dist static in production)
  if (!isProduction) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      const indexPath = path.join(distDir, 'index.html');
      if (fs.existsSync(indexPath)) {
        res.sendFile(indexPath);
      } else {
        res.status(404).send('Build output missing. Run npm run build first.');
      }
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    process.stdout.write(`Quizora server running on http://0.0.0.0:${PORT}\n`);
  });
}

startServer();
