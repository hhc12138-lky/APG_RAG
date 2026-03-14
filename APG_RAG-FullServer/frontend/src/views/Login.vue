<template>
  <div class="login-container">
    <div class="login-box">
      <div class="logo">
        <img src="../assets/deepseek.svg" alt="APG-RAG" />
      </div>
      <h1 class="system-title">算法验证与知识库问答系统</h1>

      <div class="form-container">
        <div v-if="errors.general" class="general-error">
          {{ errors.general }}
        </div>
        
        <div class="input-group" v-if="activeTab === 'register'">
          <input 
            type="text" 
            v-model="form.username" 
            placeholder="请输入用户名"
            :class="{ 'error': errors.username }"
          />
          <span class="error-message" v-if="errors.username">{{ errors.username }}</span>
        </div>

        <div class="input-group">
          <input 
            type="text" 
            v-model="form.email" 
            :placeholder="activeTab === 'login' ? '请输入用户名' : '请输入邮箱'"
            :class="{ 'error': errors.email }"
          />
          <span class="error-message" v-if="activeTab === 'register' && errors.email">{{ errors.email }}</span>
        </div>
        
        <div class="input-group password-group">
          <input 
            :type="showPassword ? 'text' : 'password'" 
            v-model="form.password" 
            placeholder="请输入密码"
            :class="{ 'error': errors.password }"
          />
          <button
            type="button"
            class="password-toggle"
            :aria-label="showPassword ? '隐藏密码' : '显示密码'"
            @click="showPassword = !showPassword"
          >
            <svg v-if="!showPassword" viewBox="0 0 24 24" fill="none">
              <path d="M2 12C4.7 7.4 8.1 5 12 5C15.9 5 19.3 7.4 22 12C19.3 16.6 15.9 19 12 19C8.1 19 4.7 16.6 2 12Z" stroke="currentColor" stroke-width="1.6"/>
              <circle cx="12" cy="12" r="3.2" stroke="currentColor" stroke-width="1.6"/>
            </svg>
            <svg v-else viewBox="0 0 24 24" fill="none">
              <path d="M3 3L21 21" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>
              <path d="M2 12C4.7 7.4 8.1 5 12 5C15.9 5 19.3 7.4 22 12C20.9 13.9 19.7 15.4 18.4 16.5" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>
              <path d="M14.6 14.6C13.9 15.3 13 15.7 12 15.7C9.9 15.7 8.2 14 8.2 12C8.2 11 8.6 10.1 9.3 9.4" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>
            </svg>
          </button>
          <span class="error-message" v-if="errors.password">{{ errors.password }}</span>
        </div>

        <div class="input-group password-group" v-if="activeTab === 'register'">
          <input 
            :type="showConfirmPassword ? 'text' : 'password'" 
            v-model="form.confirmPassword" 
            placeholder="请确认密码"
          />
          <button
            type="button"
            class="password-toggle"
            :aria-label="showConfirmPassword ? '隐藏密码' : '显示密码'"
            @click="showConfirmPassword = !showConfirmPassword"
          >
            <svg v-if="!showConfirmPassword" viewBox="0 0 24 24" fill="none">
              <path d="M2 12C4.7 7.4 8.1 5 12 5C15.9 5 19.3 7.4 22 12C19.3 16.6 15.9 19 12 19C8.1 19 4.7 16.6 2 12Z" stroke="currentColor" stroke-width="1.6"/>
              <circle cx="12" cy="12" r="3.2" stroke="currentColor" stroke-width="1.6"/>
            </svg>
            <svg v-else viewBox="0 0 24 24" fill="none">
              <path d="M3 3L21 21" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>
              <path d="M2 12C4.7 7.4 8.1 5 12 5C15.9 5 19.3 7.4 22 12C20.9 13.9 19.7 15.4 18.4 16.5" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>
              <path d="M14.6 14.6C13.9 15.3 13 15.7 12 15.7C9.9 15.7 8.2 14 8.2 12C8.2 11 8.6 10.1 9.3 9.4" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>
            </svg>
          </button>
        </div>

        <div class="agreement">
          <input type="checkbox" v-model="form.agreement" id="agreement" />
          <label for="agreement">
            我已同意 <a href="#" @click.prevent="showTerms">用户协议</a> 与 <a href="#" @click.prevent="showPrivacy">隐私政策</a>
          </label>
        </div>

        <button class="submit-btn" @click="handleSubmit" :disabled="!isFormValid">
          {{ activeTab === 'login' ? '登录' : '注册' }}
        </button>

        <div class="register-link">
          {{ activeTab === 'login' ? '还没有账号？' : '已有账号？' }}
          <a href="#" @click.prevent="handleTabChange">
            {{ activeTab === 'login' ? '立即注册' : '返回登录' }}
          </a>
        </div>
      </div>
    </div>
    <MessageBox
      v-if="showSuccessMessage"
      title="注册成功"
      message="请使用注册的账号登录"
      type="success"
      buttonText="去登录"
      @confirm="handleSuccessConfirm"
    />
  </div>
</template>

<script setup lang="ts">
import { ref, computed, watch, onMounted } from 'vue'
import { useRouter } from 'vue-router'
import { AuthService } from '../services/api'
import MessageBox from '../components/MessageBox.vue'
import { useConversationStore } from '../stores/conversation'

const router = useRouter()
const conversationStore = useConversationStore()
const activeTab = ref('login')
const showPassword = ref(false)
const showConfirmPassword = ref(false)

const form = ref({
  username: '',
  email: 'admin',
  password: '123456',
  confirmPassword: '',
  agreement: true
})

const errors = ref({
  username: '',
  email: '',
  password: '',
  general: ''
})

const showSuccessMessage = ref(false)

const validateRules = {
  username: {
    pattern: /^[a-zA-Z0-9_]{4,16}$/,
    message: '用户名必须是4-16位字母、数字或下划线'
  },
  email: {
    pattern: /^[^\s@]+@[^\s@]+\.[^\s@]+$/,
    message: '请输入有效的邮箱地址'
  },
  password: {
    pattern: /^(?=.*[a-z])(?=.*[A-Z])(?=.*\d)[a-zA-Z\d]{8,}$/,
    message: '密码必须包含大小写字母和数字，至少8位'
  }
}

const validate = (field: 'username' | 'email' | 'password', value: string) => {
  if (!value) {
    errors.value[field] = `请输入${field === 'username' ? '用户名' : field === 'email' ? '邮箱' : '密码'}`
    return false
  }
  if (!validateRules[field].pattern.test(value)) {
    errors.value[field] = validateRules[field].message
    return false
  }
  errors.value[field] = ''
  return true
}

const isFormValid = computed(() => {
  if (activeTab.value === 'login') {
    return form.value.email && 
           form.value.password &&
           form.value.agreement
  } else {
    return form.value.username && 
           form.value.email &&
           form.value.password && 
           form.value.confirmPassword && 
           form.value.password === form.value.confirmPassword &&
           form.value.agreement &&
           validate('username', form.value.username) &&
           validate('email', form.value.email) &&
           validate('password', form.value.password)
  }
})

const clearErrors = () => {
  errors.value = {
    username: '',
    email: '',
    password: '',
    general: ''
  }
}

const handleSubmit = async () => {
  if (!form.value.agreement) {
    errors.value.general = '请先同意用户协议和隐私政策'
    return
  }

  if (activeTab.value === 'login') {
    if (!form.value.email.trim() || !form.value.password.trim()) {
      errors.value.general = '请输入用户名和密码'
      return
    }
  }
  
  if (!isFormValid.value) return
  
  clearErrors()
  
  try {
    if (activeTab.value === 'register') {
      await AuthService.register({
        username: form.value.username,
        email: form.value.email,
        password: form.value.password
      })
      showSuccessMessage.value = true
      router.replace('/login')
      activeTab.value = 'login'
    } else {
      const response = await AuthService.login({
        email: form.value.email,
        password: form.value.password
      })
      localStorage.setItem('token', response.access_token)
      const userInfo = await AuthService.getUserInfo()
      localStorage.setItem('user_id', userInfo.id.toString())
      await conversationStore.createNewConversation()
      router.push('/')
    }
  } catch (error: any) {
    if (error.response?.status === 401) {
      errors.value.general = '用户名或密码错误'
    } else if (error.response?.data?.detail) {
      const detail = error.response.data.detail
      if (typeof detail === 'string') {
        errors.value.general = detail
      } else if (Array.isArray(detail)) {
        detail.forEach(err => {
          const field = err.loc[1]
          errors.value[field as keyof typeof errors.value] = err.msg
        })
      }
    } else {
      errors.value.general = '发生错误，请稍后重试'
    }
  }
}

const handleSuccessConfirm = () => {
  showSuccessMessage.value = false
  activeTab.value = 'login'
  form.value = {
    username: form.value.username,
    email: 'admin',
    password: '123456',
    confirmPassword: '',
    agreement: true
  }
}

const showTerms = () => {
  // TODO: 显示用户协议
}

const showPrivacy = () => {
  // TODO: 显示隐私政策
}

const handleTabChange = () => {
  const newTab = activeTab.value === 'login' ? 'register' : 'login'
  activeTab.value = newTab
  if (newTab === 'login') {
    form.value.email = 'admin'
    form.value.password = '123456'
    form.value.agreement = true
    errors.value.email = ''
  } else {
    form.value.email = ''
    form.value.password = ''
    errors.value.email = ''
  }
  // 更新 URL，但不触发新的导航
  router.replace(`/${newTab}`)
}

onMounted(() => {
  // 根据当前路由设置正确的标签
  activeTab.value = router.currentRoute.value.path === '/register' ? 'register' : 'login'
  if (activeTab.value === 'login') {
    form.value.email = 'admin'
    form.value.password = '123456'
    form.value.agreement = true
  } else {
    form.value.email = ''
    form.value.password = ''
  }
})

watch(() => form.value.username, (val) => {
  if (activeTab.value === 'register' && val) {
    validate('username', val)
  }
})

watch(() => form.value.email, (val) => {
  if (activeTab.value === 'register' && val) {
    validate('email', val)
  }
})

watch(() => form.value.password, (val) => {
  if (activeTab.value === 'register' && val) {
    validate('password', val)
  } else if (activeTab.value === 'login') {
    errors.value.password = ''
  }
})
</script>

<style scoped>
.login-container {
  display: flex;
  justify-content: center;
  align-items: center;
  min-height: 100vh;
  background:
    radial-gradient(1200px 560px at 20% -10%, rgba(137, 217, 209, 0.2), transparent 60%),
    radial-gradient(900px 520px at 100% 110%, rgba(186, 208, 239, 0.22), transparent 60%),
    linear-gradient(180deg, #f8fcff 0%, #f2f8fb 100%);
  padding: 32px 16px;
}

.login-box {
  width: 400px;
  padding: 38px 34px;
  background: rgba(255, 255, 255, 0.95);
  border-radius: 24px;
  border: 1px solid #dce8ef;
  box-shadow: 0 20px 40px rgba(35, 68, 94, 0.08);
  backdrop-filter: blur(4px);
}

.logo {
  text-align: center;
  margin-bottom: 18px;
}

.logo img {
  height: 44px;
}

.system-title {
  color: #274052;
  font-size: 20px;
  font-weight: 600;
  letter-spacing: 0.2px;
  text-align: center;
  margin: 0 0 24px;
}

.register-link {
  text-align: center;
  margin-top: 14px;
  color: #6f8593;
  font-size: 14px;
}

.register-link a {
  color: #2f7f8f;
  text-decoration: none;
  margin-left: 8px;
}

.register-link a:hover {
  text-decoration: underline;
}

.input-group {
  margin-bottom: 16px;
}

.password-group {
  position: relative;
}

.input-group input {
  width: 100%;
  padding: 12px 14px;
  background: #f8fcff;
  border: 1px solid #d8e6ee;
  border-radius: 12px;
  color: #2a3b47;
  font-size: 14px;
  transition: all 0.2s;
}

.password-group input {
  padding-right: 42px;
}

.input-group input::placeholder {
  color: #8aa1b0;
}

.input-group input:focus {
  border-color: rgba(89, 167, 178, 0.7);
  box-shadow: 0 0 0 4px rgba(129, 189, 201, 0.18);
  outline: none;
}

.password-toggle {
  position: absolute;
  right: 10px;
  top: 50%;
  transform: translateY(-50%);
  border: none;
  background: transparent;
  color: #6e8797;
  width: 24px;
  height: 24px;
  padding: 0;
  cursor: pointer;
}

.password-toggle svg {
  width: 22px;
  height: 22px;
}

.agreement {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-bottom: 24px;
  color: #6f8593;
  font-size: 14px;
}

.agreement a {
  color: #2f7f8f;
  text-decoration: none;
}

.submit-btn {
  width: 100%;
  padding: 12px 14px;
  background: linear-gradient(135deg, #58aab0 0%, #478fa0 100%);
  border: none;
  border-radius: 12px;
  color: #fff;
  font-size: 16px;
  font-weight: 600;
  cursor: pointer;
  transition: all 0.2s;
  box-shadow: 0 10px 20px rgba(71, 143, 160, 0.22);
}

.submit-btn:hover {
  transform: translateY(-1px);
  box-shadow: 0 14px 24px rgba(71, 143, 160, 0.28);
}

.submit-btn:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}

.error {
  border-color: #ef4444 !important;
}

.error-message {
  color: #ef4444;
  font-size: 12px;
  margin-top: 4px;
}

.general-error {
  color: #ef4444;
  text-align: center;
  margin-bottom: 16px;
}
</style> 
